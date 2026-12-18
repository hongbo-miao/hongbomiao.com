"""
Raw, Canonical and Derived assets, one partition per experiment.

Every table is shared by all experiments and carries experiment_id; materializing a partition
replaces only that experiment's rows. Nothing here knows a platform, a source or a raw format:
those come from the experiment config (experiments.py), the fetchers and the format readers.
"""

import itertools
import json
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import dagster as dg
import lance
import numpy as np
import pairing
import pyarrow as pa
import store
from compute import JobRunner, parallel_map
from experiments import Experiment, Fetch, get_experiment, load_experiments
from fetchers import fetch_source
from formats import reader
from formats.base import (
    DatasetFolder,
    DatasetTables,
    ReadContext,
    find_dataset_folders,
    read_json,
)
from pyarrow import fs
from segmentation import segmenter
from video_embeddings import EMBEDDING_DIMENSION, Embedder, decode_frames_at, normalize

PRODUCER = "sim-real-comparison-pipeline"
RAW_COMPLETE_MARKER = "_COMPLETE"

experiment_partitions = dg.StaticPartitionsDefinition(sorted(load_experiments()))


def table_metadata(
    dataset: lance.LanceDataset,
    experiment_id: str,
) -> dict[str, str | int]:
    """Plain values, so a Pipes job can report them as well as an asset."""
    return {
        "uri": dataset.uri,
        "lance_version": dataset.version,
        "rows": dataset.count_rows(),
        "experiment_rows": dataset.count_rows(
            filter=f"experiment_id = '{experiment_id}'",
        ),
    }


def with_experiment(table: pa.Table, experiment_id: str) -> pa.Table:
    return table.add_column(
        0,
        "experiment_id",
        pa.array([experiment_id] * len(table), pa.string()),
    )


def producer_columns(table: pa.Table, producer_version: str) -> pa.Table:
    rows = len(table)
    return table.append_column("producer", pa.array([PRODUCER] * rows)).append_column(
        "producer_version",
        pa.array([producer_version] * rows),
    )


def frames_by_episode(frames: pa.Table) -> dict[str, pa.Table]:
    if len(frames) == 0:
        return {}
    frames = frames.sort_by([("episode_id", "ascending"), ("frame_index", "ascending")])
    episode_ids = frames["episode_id"].to_numpy(zero_copy_only=False)
    boundaries = np.flatnonzero(episode_ids[1:] != episode_ids[:-1]) + 1
    starts = [0, *boundaries.tolist()]
    ends = [*boundaries.tolist(), len(frames)]
    return {
        episode_ids[start]: frames.slice(start, end - start)
        for start, end in zip(starts, ends, strict=True)
    }


def source_root(store_root: str, fetch: Fetch) -> str:
    """Raw folder of a source's data, shared by every experiment that reads the same data."""
    return f"{store_root}/raw/{fetch.raw_key}"


def episode_id(experiment_id: str, dataset: DatasetFolder, index: int) -> str:
    leaf = dataset.name.rstrip("/").rsplit("/", 1)[-1]
    return f"{experiment_id}/{dataset.domain}/{leaf}/ep_{index:04d}"


def task_family(task: str, choices: list[str]) -> str:
    lowered = task.lower()
    return next((choice for choice in choices if choice in lowered), "other")


def variant(dataset_name: str, pattern: str | None) -> str:
    if not pattern:
        return ""
    match = re.search(pattern, dataset_name.rsplit("/", 1)[-1])
    return match.group(1) if match else ""


# Raw


@dg.asset(
    key=["raw", "files"],
    group_name="raw",
    partitions_def=experiment_partitions,
    code_version="3",
)
def raw_files(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    """Copy each source of the experiment, unchanged and at a pinned version, into the store."""
    experiment = get_experiment(context.partition_key)
    filesystem, store_root = store.filesystem()
    sources = {}
    for source in experiment.sources:
        destination = source_root(store_root, source.fetch)
        marker = f"{destination}/{RAW_COMPLETE_MARKER}"
        if filesystem.get_file_info(marker).type == fs.FileType.File:
            context.log.info(
                f"The raw layer already holds {source.name} {source.fetch.folder}",
            )
        else:
            fetch_source(source.fetch, filesystem, destination)
            with filesystem.open_output_stream(marker) as stream:
                stream.write(datetime.now(UTC).isoformat().encode())
        index = store.raw_index_path(source.fetch.raw_key)
        if filesystem.get_file_info(index).type != fs.FileType.File:
            if isinstance(filesystem, fs.LocalFileSystem):
                filesystem.create_dir(index.rsplit("/", 1)[0], recursive=True)
            entry = {"raw_key": source.fetch.raw_key, "experiment_id": experiment.id}
            with filesystem.open_output_stream(index) as stream:
                stream.write(json.dumps(entry).encode())
        folders = find_dataset_folders(filesystem, destination, source)
        sources[source.name] = {
            "uri": store.to_uri(destination),
            "fetch": source.fetch.kind,
            "format": source.format,
            "datasets": [f"{f.domain}: {f.name}" for f in folders],
        }
    return dg.MaterializeResult(metadata={"sources": dg.MetadataValue.json(sources)})


# Canonical

CANONICAL_CODE_VERSION = "4"
CANONICAL_TABLES = (
    "experiments",
    "episodes",
    "frames",
    "video_refs",
    "signal_dictionary",
)
EXPERIMENTS_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("name", pa.string()),
        ("description", pa.string()),
        ("platform", pa.string()),
        ("platform_category", pa.string()),
        ("sources", pa.list_(pa.string())),
        ("signals", pa.list_(pa.string())),
        ("cameras", pa.list_(pa.string())),
        ("segmentation", pa.string()),
        ("pairing_signals", pa.list_(pa.string())),
        ("pairing_group_by", pa.string()),
        ("comparison_signals", pa.list_(pa.string())),
        ("idle_phases", pa.list_(pa.string())),
        ("config", pa.string()),
    ],
)


def experiment_row(experiment: Experiment) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "experiment_id": experiment.id,
                "name": experiment.name,
                "description": experiment.description,
                "platform": experiment.platform.name,
                "platform_category": experiment.platform.category,
                "sources": [
                    f"{s.name} ({s.format} via {s.fetch.kind}, {s.fetch.folder})"
                    for s in experiment.sources
                ],
                "signals": experiment.columns(),
                "cameras": [camera.name for camera in experiment.cameras],
                "segmentation": experiment.segmentation.method,
                "pairing_signals": experiment.pairing.signals,
                "pairing_group_by": experiment.pairing.group_by,
                "comparison_signals": experiment.comparison.signals,
                "idle_phases": experiment.comparison.idle_phases,
                "config": experiment.model_dump_json(),
            },
        ],
        schema=EXPERIMENTS_SCHEMA,
    )


def read_splits(
    filesystem: fs.FileSystem,
    root: str,
    experiment: Experiment,
    source_index: int,
) -> list[tuple[set[str], str, set[int]]]:
    return [
        (
            set(rule.domains),
            rule.split,
            set(read_json(filesystem, f"{root}/{rule.file}")[rule.key]),
        )
        for rule in experiment.sources[source_index].splits
    ]


def episode_rows(
    experiment: Experiment,
    source_name: str,
    source_format: str,
    source_version: str,
    dataset: DatasetFolder,
    tables: DatasetTables,
    ids: dict[int, str],
    splits: list[tuple[set[str], str, set[int]]],
) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "episode_id": ids[episode.episode_index],
                "domain": dataset.domain,
                "source": source_name,
                "dataset": dataset.name.rsplit("/", 1)[-1],
                "dataset_path": dataset.name,
                "episode_index": episode.episode_index,
                "task": episode.task,
                "task_family": task_family(
                    episode.task,
                    experiment.labels.task_family_choices,
                ),
                "variant": variant(dataset.name, experiment.labels.variant_pattern),
                "length_frames": episode.length_frames,
                "duration_s": episode.length_frames / episode.fps,
                "fps": episode.fps,
                "split": next(
                    (
                        split
                        for domains, split, indices in splits
                        if dataset.domain in domains
                        and episode.episode_index in indices
                    ),
                    "train",
                ),
                "platform": experiment.platform.name,
                "platform_category": experiment.platform.category,
                "format": source_format,
                "source_version": source_version,
                "attributes": json.dumps(episode.attributes),
            }
            for episode in tables.episodes
        ],
    )


DatasetTask = tuple[str, int, DatasetFolder]


def read_dataset_folder(task: DatasetTask) -> dict[str, pa.Table]:
    """Read one dataset folder into episodes, frames and video_refs; runs as a Ray task."""
    experiment_id, position, dataset = task
    experiment = get_experiment(experiment_id)
    source = experiment.sources[position]
    filesystem, store_root = store.filesystem()
    root = source_root(store_root, source.fetch)
    splits = read_splits(filesystem, root, experiment, position)
    tables = reader(source.format)(
        ReadContext(
            experiment=experiment,
            source=source,
            dataset=dataset,
            filesystem=filesystem,
            to_uri=store.to_uri,
        ),
    )
    ids = {
        episode.episode_index: episode_id(
            experiment.id,
            dataset,
            episode.episode_index,
        )
        for episode in tables.episodes
    }
    episodes = episode_rows(
        experiment,
        source.name,
        source.format,
        source.fetch.folder,
        dataset,
        tables,
        ids,
        splits,
    )
    frames = tables.frames
    frame_ids = [ids[int(i)] for i in frames["episode_index"].to_numpy()]
    frames = frames.drop_columns(["episode_index"])
    frames = frames.add_column(
        0,
        "episode_id",
        pa.array(frame_ids, pa.string()),
    )
    frames = frames.add_column(
        1,
        "domain",
        pa.array([dataset.domain] * len(frames), pa.string()),
    )
    video_refs = pa.Table.from_pylist(
        [
            {
                "episode_id": ids[video.episode_index],
                "domain": dataset.domain,
                "camera": video.camera,
                "uri": video.uri,
                "from_s": video.from_s,
                "to_s": video.to_s,
                "codec": video.codec,
                "width": video.width,
                "height": video.height,
                "fps": video.fps,
            }
            for video in tables.videos
        ],
    )
    return {"episodes": episodes, "frames": frames, "video_refs": video_refs}


def read_experiment_sources(experiment: Experiment) -> dict[str, pa.Table]:
    """Read every dataset folder of every source with its format reader, in parallel."""
    filesystem, store_root = store.filesystem()
    tasks: list[DatasetTask] = [
        (experiment.id, position, dataset)
        for position, source in enumerate(experiment.sources)
        for dataset in find_dataset_folders(
            filesystem,
            source_root(store_root, source.fetch),
            source,
        )
    ]
    parts: dict[str, list[pa.Table]] = defaultdict(list)
    for result in parallel_map(read_dataset_folder, tasks):
        for name, table in result.items():
            parts[name].append(table)
    tables = {
        name: pa.concat_tables(parts[name], promote_options="permissive")
        for name in ("episodes", "frames", "video_refs")
    }
    episode_ids = tables["episodes"]["episode_id"].to_pylist()
    if len(episode_ids) != len(set(episode_ids)):
        message = (
            f"{experiment.id}: episode ids repeat; give dataset folders distinct names"
        )
        raise ValueError(message)
    tables["experiments"] = experiment_row(experiment)
    tables["signal_dictionary"] = experiment.signal_dictionary()
    return tables


@dg.multi_asset(
    specs=[
        dg.AssetSpec(
            ["canonical", name],
            deps=[raw_files],
            group_name="canonical",
            code_version=CANONICAL_CODE_VERSION,
        )
        for name in CANONICAL_TABLES
    ],
    partitions_def=experiment_partitions,
)
def canonical_tables(
    context: dg.AssetExecutionContext,
    compute: JobRunner,
) -> Iterator[dg.MaterializeResult]:
    """Read the experiment's raw data into the shared Canonical tables, as a Ray job (jobs/canonical.py)."""
    invocation = compute.run(
        context,
        "jobs.canonical",
        {"experiment_id": context.partition_key},
    )
    yield from invocation.get_results()


def write_canonical_tables(experiment: Experiment) -> dict[str, dict[str, str | int]]:
    """Read the experiment's sources and replace its rows in every Canonical table."""
    tables = read_experiment_sources(experiment)
    written = {}
    for name in CANONICAL_TABLES:
        table = tables[name]
        if "experiment_id" not in table.column_names:
            table = with_experiment(table, experiment.id)
        dataset = store.replace_experiment("canonical", name, table, experiment.id)
        written[name] = table_metadata(dataset, experiment.id)
    return written


@dg.asset_check(asset=dg.AssetKey(["canonical", "frames"]))
def frames_time_increases() -> dg.AssetCheckResult:
    frames = store.open_table("canonical", "frames").to_table(
        columns=["episode_id", "frame_index", "t_s"],
    )
    bad = [
        episode
        for episode, table in frames_by_episode(frames).items()
        if np.any(np.diff(table["t_s"].to_numpy()) <= 0)
    ]
    return dg.AssetCheckResult(
        passed=not bad,
        metadata={"episodes_with_non_increasing_time": dg.MetadataValue.json(bad[:20])},
    )


@dg.asset_check(asset=dg.AssetKey(["canonical", "video_refs"]))
def every_episode_has_all_cameras() -> dg.AssetCheckResult:
    episodes = store.read_table("canonical", "episodes").select(
        ["experiment_id", "episode_id"],
    )
    cameras: dict[str, set[str]] = defaultdict(set)
    for row in store.read_table("canonical", "video_refs").to_pylist():
        cameras[row["episode_id"]].add(row["camera"])
    configs = load_experiments()
    missing = sorted(
        row["episode_id"]
        for row in episodes.to_pylist()
        if row["experiment_id"] in configs
        and cameras[row["episode_id"]]
        != {camera.name for camera in configs[row["experiment_id"]].cameras}
    )
    return dg.AssetCheckResult(
        passed=not missing,
        metadata={"episodes_missing_a_camera": dg.MetadataValue.json(missing[:20])},
    )


# Derived

PHASES_CODE_VERSION = "2"
PHASES_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("episode_id", pa.string()),
        ("domain", pa.string()),
        ("phase_index", pa.int64()),
        ("phase", pa.string()),
        ("frame_start", pa.int64()),
        ("frame_end", pa.int64()),
        ("t0_s", pa.float64()),
        ("t1_s", pa.float64()),
        ("duration_s", pa.float64()),
        ("uri", pa.string()),
    ],
)
EVENTS_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("episode_id", pa.string()),
        ("domain", pa.string()),
        ("event", pa.string()),
        ("frame_index", pa.int64()),
        ("t_s", pa.float64()),
        ("value", pa.float64()),
        ("description", pa.string()),
    ],
)


def segment_experiment(experiment: Experiment) -> tuple[list[dict], list[dict]]:
    frames = store.read_experiment("canonical", "frames", experiment.id)
    segment = segmenter(experiment.segmentation.method)
    phase_rows: list[dict] = []
    event_rows: list[dict] = []
    for episode, table in frames_by_episode(frames).items():
        t_s = table["t_s"].to_numpy()
        frame_index = table["frame_index"].to_numpy()
        domain = table["domain"][0].as_py()
        phases, events = segment(table, experiment.segmentation.params)
        frame_period = float(np.median(np.diff(t_s))) if len(t_s) > 1 else 0.0
        for position, phase in enumerate(phases):
            t0 = float(t_s[phase.start])
            t1 = float(t_s[phase.end - 1]) + frame_period
            phase_rows.append(
                {
                    "experiment_id": experiment.id,
                    "episode_id": episode,
                    "domain": domain,
                    "phase_index": position,
                    "phase": phase.name,
                    "frame_start": int(frame_index[phase.start]),
                    "frame_end": int(frame_index[phase.end - 1]) + 1,
                    "t0_s": t0,
                    "t1_s": t1,
                    "duration_s": t1 - t0,
                    "uri": f"episode://{episode}@{t0:.2f}-{t1:.2f}",
                },
            )
        event_rows.extend(
            {
                "experiment_id": experiment.id,
                "episode_id": episode,
                "domain": domain,
                "event": event.name,
                "frame_index": int(frame_index[event.frame]),
                "t_s": float(t_s[event.frame]),
                "value": event.value,
                "description": event.description,
            }
            for event in events
        )
    return phase_rows, event_rows


@dg.multi_asset(
    specs=[
        dg.AssetSpec(
            ["derived", name],
            deps=[dg.AssetKey(["canonical", "frames"])],
            group_name="derived",
            code_version=PHASES_CODE_VERSION,
        )
        for name in ("phases", "events")
    ],
    partitions_def=experiment_partitions,
)
def derived_phases_and_events(
    context: dg.AssetExecutionContext,
) -> Iterator[dg.MaterializeResult]:
    """Segment every episode into phases, with point events, by the experiment's segmentation method."""
    experiment = get_experiment(context.partition_key)
    phase_rows, event_rows = segment_experiment(experiment)
    for name, table in (
        ("phases", pa.Table.from_pylist(phase_rows, schema=PHASES_SCHEMA)),
        ("events", pa.Table.from_pylist(event_rows, schema=EVENTS_SCHEMA)),
    ):
        dataset = store.replace_experiment(
            "derived",
            name,
            producer_columns(table, PHASES_CODE_VERSION),
            experiment.id,
        )
        yield dg.MaterializeResult(
            asset_key=["derived", name],
            metadata=table_metadata(dataset, experiment.id),
        )


# Stats: small per-experiment aggregates, so dashboards read these instead of frames

STATS_CODE_VERSION = "1"
PHASE_STATS_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("domain", pa.string()),
        ("phase", pa.string()),
        ("usual_index", pa.int64()),
        ("episodes", pa.int64()),
        ("mean_s", pa.float64()),
        ("p50_s", pa.float64()),
        ("p90_s", pa.float64()),
        ("min_s", pa.float64()),
        ("max_s", pa.float64()),
    ],
)
SIGNAL_STATS_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("domain", pa.string()),
        ("phase", pa.string()),
        ("signal", pa.string()),
        ("frames", pa.int64()),
        ("mean", pa.float64()),
        ("std", pa.float64()),
        ("min", pa.float64()),
        ("max", pa.float64()),
    ],
)


def phase_stats(experiment_id: str, phases: list[dict]) -> pa.Table:
    """Phase durations per domain and phase."""
    durations: dict[tuple[str, str], list[float]] = defaultdict(list)
    indexes: dict[tuple[str, str], list[int]] = defaultdict(list)
    for phase in phases:
        key = (phase["domain"], phase["phase"])
        durations[key].append(phase["t1_s"] - phase["t0_s"])
        indexes[key].append(phase["phase_index"])
    rows = []
    for (domain, name), values in sorted(durations.items()):
        array = np.array(values)
        rows.append(
            {
                "experiment_id": experiment_id,
                "domain": domain,
                "phase": name,
                "usual_index": int(np.median(indexes[(domain, name)])),
                "episodes": len(array),
                "mean_s": float(array.mean()),
                "p50_s": float(np.percentile(array, 50)),
                "p90_s": float(np.percentile(array, 90)),
                "min_s": float(array.min()),
                "max_s": float(array.max()),
            },
        )
    return pa.Table.from_pylist(rows, schema=PHASE_STATS_SCHEMA)


def signal_stats(
    experiment: Experiment,
    frames: pa.Table,
    phases: list[dict],
) -> pa.Table:
    """Each signal's distribution per domain and phase, over the frames inside each phase."""
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for phase in phases:
        by_episode[phase["episode_id"]].append(phase)
    values: dict[tuple[str, str, str], list[np.ndarray]] = defaultdict(list)
    for episode, episode_frames in frames_by_episode(frames).items():
        episode_phases = sorted(by_episode.get(episode, []), key=lambda p: p["t0_s"])
        if not episode_phases:
            continue
        times = episode_frames["t_s"].to_numpy()
        starts = np.array([phase["t0_s"] for phase in episode_phases])
        ends = np.array([phase["t1_s"] for phase in episode_phases])
        # The last phase that starts at or before each frame, if the frame is inside it
        which = np.searchsorted(starts, times, side="right") - 1
        inside = (which >= 0) & (times <= ends[np.clip(which, 0, None)])
        for signal in experiment.columns():
            column = episode_frames[signal].to_numpy(zero_copy_only=False)
            column = column.astype(np.float64)
            for position, phase in enumerate(episode_phases):
                selected = column[inside & (which == position)]
                selected = selected[~np.isnan(selected)]
                if len(selected):
                    values[(phase["domain"], phase["phase"], signal)].append(selected)
    rows = []
    for (domain, name, signal), chunks in sorted(values.items()):
        array = np.concatenate(chunks)
        rows.append(
            {
                "experiment_id": experiment.id,
                "domain": domain,
                "phase": name,
                "signal": signal,
                "frames": len(array),
                "mean": float(array.mean()),
                "std": float(array.std()),
                "min": float(array.min()),
                "max": float(array.max()),
            },
        )
    return pa.Table.from_pylist(rows, schema=SIGNAL_STATS_SCHEMA)


@dg.multi_asset(
    specs=[
        dg.AssetSpec(
            ["derived", name],
            deps=[
                dg.AssetKey(["derived", "phases"]),
                dg.AssetKey(["canonical", "frames"]),
            ],
            group_name="derived",
            code_version=STATS_CODE_VERSION,
        )
        for name in ("phase_stats", "signal_stats")
    ],
    partitions_def=experiment_partitions,
)
def derived_stats(context: dg.AssetExecutionContext) -> Iterator[dg.MaterializeResult]:
    """Phase durations and signal distributions per domain and phase, for dashboards."""
    experiment = get_experiment(context.partition_key)
    phases = store.read_experiment("derived", "phases", experiment.id).to_pylist()
    frames = store.open_table("canonical", "frames").to_table(
        columns=["episode_id", "frame_index", "t_s", *experiment.columns()],
        filter=f"experiment_id = '{experiment.id}'",
    )
    for name, table in (
        ("phase_stats", phase_stats(experiment.id, phases)),
        ("signal_stats", signal_stats(experiment, frames, phases)),
    ):
        dataset = store.replace_experiment(
            "derived",
            name,
            producer_columns(table, STATS_CODE_VERSION),
            experiment.id,
        )
        yield dg.MaterializeResult(
            asset_key=["derived", name],
            metadata=table_metadata(dataset, experiment.id),
        )


@dg.asset_check(asset=dg.AssetKey(["derived", "phases"]))
def phases_cover_episodes() -> dg.AssetCheckResult:
    phases = store.read_table("derived", "phases").to_pylist()
    by_episode: dict[str, list[dict]] = defaultdict(list)
    for row in phases:
        by_episode[row["episode_id"]].append(row)
    gaps = []
    unsegmented = []
    for episode, rows in by_episode.items():
        rows.sort(key=lambda row: row["phase_index"])
        if any(a["frame_end"] != b["frame_start"] for a, b in itertools.pairwise(rows)):
            gaps.append(episode)
        if rows[0]["phase"] == "unsegmented":
            unsegmented.append(episode)
    unsegmented_share = len(unsegmented) / max(1, len(by_episode))
    return dg.AssetCheckResult(
        passed=not gaps and unsegmented_share < 0.1,
        metadata={
            "episodes_with_gaps": dg.MetadataValue.json(gaps[:20]),
            "unsegmented_episodes": dg.MetadataValue.json(unsegmented[:20]),
            "unsegmented_share": dg.MetadataValue.float(unsegmented_share),
        },
    )


PAIRS_CODE_VERSION = "2"


def pair_rows(experiment: Experiment) -> list[dict]:
    signals = experiment.pairing.signals
    episodes = store.read_experiment("canonical", "episodes", experiment.id).to_pylist()
    frames = store.open_table("canonical", "frames").to_table(
        columns=["episode_id", "frame_index", "t_s", *signals],
        filter=f"experiment_id = '{experiment.id}'",
    )
    trajectories = {
        episode: pairing.resample(
            table["t_s"].to_numpy(),
            np.stack([table[c].to_numpy() for c in signals], axis=1),
        )
        for episode, table in frames_by_episode(frames).items()
    }
    durations = {row["episode_id"]: row["duration_s"] for row in episodes}
    group_by = experiment.pairing.group_by
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in episodes:
        groups[str(row[group_by]) if group_by else "all"].append(row)
    rows = []
    for group, members in sorted(groups.items()):
        real = [r["episode_id"] for r in members if r["domain"] == "real"]
        sim = [r["episode_id"] for r in members if r["domain"] == "sim"]
        if not real or not sim:
            continue
        distances = pairing.trajectory_rmse(
            np.stack([trajectories[e] for e in real]),
            np.stack([trajectories[e] for e in sim]),
        )
        for row, column, rank, distance in pairing.nearest(
            distances,
            experiment.pairing.per_real_episode,
        ):
            rows.append(
                {
                    "experiment_id": experiment.id,
                    "pair_id": f"{real[row]}|{sim[column]}",
                    "real_episode_id": real[row],
                    "sim_episode_id": sim[column],
                    "group": group,
                    "rank": rank,
                    "trajectory_rmse": distance,
                    "duration_ratio": durations[sim[column]] / durations[real[row]],
                    "method": f"trajectory_rms_{pairing.RESAMPLE_POINTS}({','.join(signals)})",
                },
            )
    return rows


@dg.asset(
    key=["derived", "pairs"],
    deps=[dg.AssetKey(["canonical", "episodes"]), dg.AssetKey(["canonical", "frames"])],
    group_name="derived",
    partitions_def=experiment_partitions,
    code_version=PAIRS_CODE_VERSION,
)
def derived_pairs(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    """Pair each real episode with its closest sim episodes in the same group, by the pairing signals."""
    experiment = get_experiment(context.partition_key)
    table = producer_columns(
        pa.Table.from_pylist(pair_rows(experiment)),
        PAIRS_CODE_VERSION,
    )
    dataset = store.replace_experiment("derived", "pairs", table, experiment.id)
    return dg.MaterializeResult(metadata=table_metadata(dataset, experiment.id))


EMBEDDINGS_CODE_VERSION = "2"
EMBEDDING_ROW_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("episode_id", pa.string()),
        ("domain", pa.string()),
        ("phase_index", pa.int64()),
        ("phase", pa.string()),
        ("camera", pa.string()),
        ("t_s", pa.float64()),
        ("video_time_s", pa.float64()),
        ("model", pa.string()),
    ],
)
MODEL_NAME = "dinov2-small"
MODEL_REVISION_SHORT = "8b1f705"


@dg.asset(
    key=["derived", "phase_embeddings"],
    deps=[dg.AssetKey(["derived", "phases"]), dg.AssetKey(["canonical", "video_refs"])],
    group_name="derived",
    partitions_def=experiment_partitions,
    code_version=EMBEDDINGS_CODE_VERSION,
)
def derived_phase_embeddings(
    context: dg.AssetExecutionContext,
    compute: JobRunner,
) -> dg.MaterializeResult:
    """Embed the middle frame of every phase, per camera, with DINOv2-small, as a Ray job (jobs/embeddings.py)."""
    invocation = compute.run(
        context,
        "jobs.embeddings",
        {"experiment_id": context.partition_key},
    )
    return invocation.get_materialize_result()


KeyframeTask = tuple[str, list[tuple[dict, str, float]]]


@cache
def embedder() -> Embedder:
    """Load the model once per process, so a Ray worker reuses it across tasks."""
    return Embedder()


def embed_video(task: KeyframeTask) -> list[dict]:
    """Fetch one video file, decode its keyframes and embed them; runs as a Ray task."""
    uri, keyframes = task
    filesystem, _ = store.filesystem()
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory) / "video.mp4"
        fs.copy_files(
            uri.removeprefix("s3://"),
            str(local),
            source_filesystem=filesystem,
            destination_filesystem=fs.LocalFileSystem(),
        )
        images = decode_frames_at(local, [time for _, _, time in keyframes])
    vectors = embedder().embed([images[time] for _, _, time in keyframes])
    return [
        {
            "experiment_id": phase["experiment_id"],
            "episode_id": phase["episode_id"],
            "domain": phase["domain"],
            "phase_index": phase["phase_index"],
            "phase": phase["phase"],
            "camera": camera,
            "t_s": (phase["t0_s"] + phase["t1_s"]) / 2,
            "video_time_s": time,
            "model": f"{MODEL_NAME}@{MODEL_REVISION_SHORT}",
            "embedding": vector,
        }
        for (phase, camera, time), vector in zip(keyframes, vectors, strict=True)
    ]


def write_phase_embeddings(experiment: Experiment) -> dict[str, str | int]:
    """Embed every phase keyframe of the experiment, one task per video file, and replace its rows."""
    phases = store.read_experiment("derived", "phases", experiment.id).to_pylist()
    references = store.read_experiment(
        "canonical",
        "video_refs",
        experiment.id,
    ).to_pylist()
    reference_by_key = {(r["episode_id"], r["camera"]): r for r in references}

    # Group the keyframes by video file so each file is fetched and decoded once
    wanted: dict[str, list[tuple[dict, str, float]]] = defaultdict(list)
    for phase in phases:
        middle_s = (phase["t0_s"] + phase["t1_s"]) / 2
        for camera in experiment.cameras:
            reference = reference_by_key.get((phase["episode_id"], camera.name))
            if reference is not None:
                wanted[reference["uri"]].append(
                    (phase, camera.name, round(reference["from_s"] + middle_s, 4)),
                )

    rows = list(
        itertools.chain.from_iterable(
            parallel_map(embed_video, sorted(wanted.items())),
        ),
    )
    embeddings = (
        np.stack([row.pop("embedding") for row in rows]).astype(np.float32)
        if rows
        else np.zeros((0, EMBEDDING_DIMENSION), dtype=np.float32)
    )
    table = pa.Table.from_pylist(rows, schema=EMBEDDING_ROW_SCHEMA).append_column(
        "embedding",
        pa.FixedSizeListArray.from_arrays(
            pa.array(embeddings.ravel()),
            EMBEDDING_DIMENSION,
        ),
    )
    table = producer_columns(table, EMBEDDINGS_CODE_VERSION)
    dataset = store.replace_experiment(
        "derived",
        "phase_embeddings",
        table,
        experiment.id,
    )
    return table_metadata(dataset, experiment.id)


CARDS_CODE_VERSION = "4"


def describe_episode(
    experiment: Experiment,
    episode: dict,
    phases: list[dict],
    events: list[dict],
) -> str:
    phase_text = ", ".join(
        f"{p['phase']} {p['t0_s']:.1f}-{p['t1_s']:.1f} s" for p in phases
    )
    event_text = "".join(
        f" {e['description']} ({e['event']}, {e['value']:.1f}) at {e['t_s']:.1f} s."
        for e in events
    )
    source = "simulated" if episode["domain"] == "sim" else "real"
    variant_text = f" ({episode['variant']})" if episode["variant"] else ""
    platform = experiment.platform
    return (
        f"{platform.name} {platform.category.replace('_', ' ')} {source} episode "
        f"{episode['episode_index']} "
        f"of {episode['dataset']} in experiment {experiment.name}: "
        f"{episode['task']}{variant_text}, task family {episode['task_family']}, "
        f"{episode['split']} split. "
        f"{episode['length_frames']} frames, {episode['duration_s']:.1f} s. "
        f"Phases: {phase_text}.{event_text}"
    )


def mean_embeddings(experiment_id: str) -> dict[str, list[np.ndarray]]:
    table = store.read_experiment("derived", "phase_embeddings", experiment_id)
    vectors: dict[str, list[np.ndarray]] = defaultdict(list)
    if len(table) == 0:
        return vectors
    matrix = table["embedding"].combine_chunks().flatten().to_numpy()
    matrix = matrix.reshape(-1, EMBEDDING_DIMENSION)
    for episode, vector in zip(table["episode_id"].to_pylist(), matrix, strict=True):
        vectors[episode].append(vector)
    return vectors


@dg.asset(
    key=["derived", "episode_cards"],
    deps=[
        dg.AssetKey(["canonical", "episodes"]),
        dg.AssetKey(["derived", "phases"]),
        dg.AssetKey(["derived", "events"]),
        dg.AssetKey(["derived", "phase_embeddings"]),
    ],
    group_name="derived",
    partitions_def=experiment_partitions,
    code_version=CARDS_CODE_VERSION,
)
def derived_episode_cards(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    """One searchable row per episode: a text description (full-text index) and a mean embedding."""
    experiment = get_experiment(context.partition_key)
    episodes = store.read_experiment("canonical", "episodes", experiment.id).to_pylist()
    phases: dict[str, list[dict]] = defaultdict(list)
    for row in store.read_experiment("derived", "phases", experiment.id).to_pylist():
        phases[row["episode_id"]].append(row)
    events: dict[str, list[dict]] = defaultdict(list)
    for row in store.read_experiment("derived", "events", experiment.id).to_pylist():
        events[row["episode_id"]].append(row)
    vectors = mean_embeddings(experiment.id)

    descriptions = []
    card_vectors = []
    for episode in episodes:
        ordered = sorted(phases[episode["episode_id"]], key=lambda p: p["phase_index"])
        descriptions.append(
            describe_episode(
                experiment,
                episode,
                ordered,
                events[episode["episode_id"]],
            ),
        )
        stacked = vectors.get(episode["episode_id"])
        card_vectors.append(
            normalize(np.mean(stacked, axis=0))
            if stacked
            else np.zeros(EMBEDDING_DIMENSION, dtype=np.float32),
        )
    table = pa.table(
        {
            "experiment_id": [experiment.id] * len(episodes),
            "episode_id": [e["episode_id"] for e in episodes],
            "domain": [e["domain"] for e in episodes],
            "task_family": [e["task_family"] for e in episodes],
            "split": [e["split"] for e in episodes],
            "description": descriptions,
            "embedding": pa.FixedSizeListArray.from_arrays(
                pa.array(np.stack(card_vectors).astype(np.float32).ravel()),
                EMBEDDING_DIMENSION,
            ),
        },
    )
    dataset = store.replace_experiment(
        "derived",
        "episode_cards",
        producer_columns(table, CARDS_CODE_VERSION),
        experiment.id,
    )
    # Rebuilt over all experiments, so new rows are indexed too
    dataset.create_scalar_index("description", index_type="INVERTED", replace=True)
    return dg.MaterializeResult(metadata=table_metadata(dataset, experiment.id))


FINDINGS_SCHEMA = pa.schema(
    [
        ("finding_id", pa.string()),
        ("created_at", pa.timestamp("us", tz="UTC")),
        ("author", pa.string()),
        ("experiment_id", pa.string()),
        ("real_episode_id", pa.string()),
        ("sim_episode_id", pa.string()),
        ("phase", pa.string()),
        ("signal", pa.string()),
        ("severity", pa.string()),
        ("title", pa.string()),
        ("body", pa.string()),
        ("evidence_uri", pa.string()),
    ],
)


@dg.asset(key=["derived", "findings"], group_name="derived", code_version="2")
def derived_findings() -> dg.MaterializeResult:
    """Create the findings table agents append to, shared by all experiments; existing findings are kept."""
    try:
        dataset = store.open_table("derived", "findings")
        missing = [f for f in FINDINGS_SCHEMA if f.name not in dataset.schema.names]
        if missing:
            dataset.add_columns(missing)
            dataset = store.open_table("derived", "findings")
    except (FileNotFoundError, ValueError, OSError):
        dataset = store.write_table(
            "derived",
            "findings",
            FINDINGS_SCHEMA.empty_table(),
        )
    return dg.MaterializeResult(
        metadata={
            "uri": dg.MetadataValue.text(dataset.uri),
            "rows": dg.MetadataValue.int(dataset.count_rows()),
        },
    )
