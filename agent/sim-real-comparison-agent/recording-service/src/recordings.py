import hashlib
import io
import json
import os
from collections.abc import Callable
from typing import BinaryIO
from urllib.parse import quote

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import rerun as rr
import rerun.blueprint as rrb
import store
from pyarrow import fs


def resolve_experiment_id(id_or_name: str) -> str:
    """Return the id of the experiment with this id or name, from the experiments table."""
    escaped = id_or_name.replace("'", "''")
    rows = store.open_table("canonical", "experiments").to_table(
        columns=["experiment_id"],
        filter=f"experiment_id = '{escaped}' OR name = '{escaped}'",
    )
    if len(rows) == 0:
        message = f"Unknown experiment {id_or_name}"
        raise ValueError(message)
    return rows["experiment_id"][0].as_py()


def pick_pair(
    real_episode_id: str,
    sim_episode_id: str,
    experiment_id: str = "",
) -> tuple[str, str]:
    if real_episode_id and sim_episode_id:
        return real_episode_id, sim_episode_id
    pairs = store.read_table("derived", "pairs")
    if experiment_id:
        pairs = pairs.filter(
            pc.equal(pairs["experiment_id"], resolve_experiment_id(experiment_id)),
        )
    if real_episode_id:
        pairs = pairs.filter(pc.equal(pairs["real_episode_id"], real_episode_id))
    pairs = pairs.sort_by([("rank", "ascending"), ("trajectory_rmse", "ascending")])
    if len(pairs) == 0:
        message = f"No pair found for {real_episode_id or 'any real episode'}"
        raise ValueError(message)
    return pairs["real_episode_id"][0].as_py(), pairs["sim_episode_id"][0].as_py()


EPISODE_TIMELINE = "episode_time"
# Sim times stretched phase by phase onto the real episode's clock
ALIGNED_TIMELINE = "aligned_time"
COLORS = {"real": (37, 99, 235), "sim": (234, 88, 12)}


def phase_breaks(
    real_phases: list[dict],
    sim_phases: list[dict],
) -> tuple[np.ndarray, np.ndarray]:
    """Return matching boundaries of the shared phases: sim times and their real times."""
    sim_by_name = {phase["phase"]: phase for phase in sim_phases}
    sim_breaks: list[float] = []
    real_breaks: list[float] = []
    for real in sorted(real_phases, key=lambda phase: phase["phase_index"]):
        sim = sim_by_name.get(real["phase"])
        if sim is None:
            continue
        for sim_time, real_time in (
            (sim["t0_s"], real["t0_s"]),
            (sim["t1_s"], real["t1_s"]),
        ):
            # Keep both sides increasing so the mapping stays one to one
            if not sim_breaks or (
                sim_time > sim_breaks[-1] and real_time > real_breaks[-1]
            ):
                sim_breaks.append(sim_time)
                real_breaks.append(real_time)
    return np.array(sim_breaks), np.array(real_breaks)


def align_times(
    times_s: np.ndarray,
    sim_breaks: np.ndarray,
    real_breaks: np.ndarray,
) -> np.ndarray:
    """Map sim times onto the real clock; outside the shared phases, shift without stretching."""
    if len(sim_breaks) < 2:
        return times_s
    aligned = np.interp(times_s, sim_breaks, real_breaks)
    before = times_s < sim_breaks[0]
    after = times_s > sim_breaks[-1]
    aligned[before] = real_breaks[0] + (times_s[before] - sim_breaks[0])
    aligned[after] = real_breaks[-1] + (times_s[after] - sim_breaks[-1])
    return aligned


def read_episode(name: str, layer: str, episode_id: str) -> pa.Table:
    return store.open_table(layer, name).to_table(
        filter=pc.field("episode_id") == episode_id,
    )


def time_columns(
    times_s: np.ndarray,
    to_aligned: Callable[[np.ndarray], np.ndarray],
) -> list[rr.TimeColumn]:
    return [
        rr.TimeColumn(EPISODE_TIMELINE, duration=times_s),
        rr.TimeColumn(ALIGNED_TIMELINE, duration=to_aligned(times_s)),
    ]


def clip_video(source: BinaryIO, from_s: float, to_s: float) -> tuple[bytes, float]:
    """
    Copy the part of an MP4 covering [from_s, to_s) into a new MP4 without re-encoding.

    The clip starts at the keyframe at or before from_s. Returns the clip and the source time of
    its first frame, which is time 0 in the clip.
    """
    clip = io.BytesIO()
    with av.open(source) as container, av.open(clip, "w", format="mp4") as output:
        stream = container.streams.video[0]
        # Opaque: copy the codec parameters without opening an encoder, since packets are only copied
        output_stream = output.add_stream_from_template(stream, opaque=True)
        time_base = stream.time_base
        if time_base is None:
            message = "Video stream has no time base"
            raise ValueError(message)
        container.seek(int(from_s / time_base), stream=stream, backward=True)
        first_pts: int | None = None
        for packet in container.demux(stream):
            if packet.pts is None or packet.dts is None:
                continue
            if packet.pts * time_base >= to_s:
                break
            if first_pts is None:
                if not packet.is_keyframe:
                    continue
                first_pts = packet.pts
            packet.pts -= first_pts
            packet.dts -= first_pts
            packet.stream = output_stream
            output.mux(packet)
    if first_pts is None:
        message = f"No frames between {from_s} s and {to_s} s"
        raise ValueError(message)
    return clip.getvalue(), float(first_pts * time_base)


def log_episode(
    recording: rr.RecordingStream,
    episode_id: str,
    label: str,
    signals: list[str],
    to_aligned: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Log one episode's videos, signals and phases on its own time and on the aligned time."""
    frames = read_episode("frames", "canonical", episode_id).sort_by("frame_index")
    times = time_columns(frames["t_s"].to_numpy(), to_aligned)
    for signal in signals:
        # Real and sim share signals/<signal>/, so one plot overlays both
        entity = f"signals/{signal}/{label}"
        rr.log(
            entity,
            rr.SeriesLines(colors=[COLORS[label]], names=[label], widths=[2.0]),
            static=True,
            recording=recording,
        )
        rr.send_columns(
            entity,
            indexes=times,
            columns=rr.Scalars.columns(
                scalars=frames[signal].to_numpy().astype(np.float64),
            ),
            recording=recording,
        )

    phases = read_episode("phases", "derived", episode_id).sort_by("phase_index")
    rr.send_columns(
        f"{label}/phases",
        indexes=time_columns(phases["t0_s"].to_numpy(), to_aligned),
        columns=rr.TextLog.columns(
            text=[f"{label} {phase}" for phase in phases["phase"].to_pylist()],
        ),
        recording=recording,
    )

    filesystem, _ = store.filesystem()
    for reference in read_episode("video_refs", "canonical", episode_id).to_pylist():
        # A video file can hold many episodes; send only this episode's part of it
        with filesystem.open_input_file(
            reference["uri"].removeprefix("s3://"),
        ) as source:
            clip, clip_start_s = clip_video(
                source,
                reference["from_s"],
                reference["to_s"],
            )
        entity = f"{label}/cameras/{reference['camera']}"
        video = rr.AssetVideo(contents=clip, media_type="video/mp4")
        rr.log(entity, video, static=True, recording=recording)
        clip_ns = video.read_frame_timestamps_nanos()
        source_ns = clip_ns + round(clip_start_s * 1e9)
        start_ns = round(reference["from_s"] * 1e9)
        inside = (source_ns >= start_ns) & (source_ns < round(reference["to_s"] * 1e9))
        rr.send_columns(
            entity,
            indexes=time_columns((source_ns[inside] - start_ns) / 1e9, to_aligned),
            columns=rr.VideoFrameReference.columns_nanos(clip_ns[inside]),
            recording=recording,
        )


def episode_experiment(episode_id: str) -> dict:
    """Return the experiments row of the experiment an episode belongs to."""
    episodes = read_episode("episodes", "canonical", episode_id)
    if len(episodes) == 0:
        message = f"Unknown episode {episode_id}"
        raise ValueError(message)
    experiment_id = episodes["experiment_id"][0].as_py()
    return store.read_experiment("canonical", "experiments", experiment_id).to_pylist()[
        0
    ]


def signal_quantities(experiment_id: str, signals: list[str]) -> dict[str, list[str]]:
    """Group signal columns by their quantity from the signal dictionary, in signal order."""
    dictionary = store.read_experiment("canonical", "signal_dictionary", experiment_id)
    quantity_of = dict(
        zip(
            dictionary["column"].to_pylist(),
            dictionary["quantity"].to_pylist(),
            strict=True,
        ),
    )
    groups: dict[str, list[str]] = {}
    for signal in signals:
        groups.setdefault(quantity_of.get(signal, "other"), []).append(signal)
    return groups


def layout(
    episodes: dict[str, str],
    signal_groups: dict[str, list[str]],
    camera_names: list[str],
) -> rrb.Blueprint:
    """Cameras, if any, side by side on top; below, one tab per quantity with a plot per signal."""
    cameras = [
        rrb.Spatial2DView(
            origin=f"{label}/cameras/{camera}",
            name=f"{label} {camera}: {episodes[label].rsplit('/', 1)[-1]}",
        )
        for camera in camera_names
        for label in episodes
    ]
    quantity_tabs = [
        rrb.Grid(
            *(
                rrb.TimeSeriesView(origin=f"signals/{signal}", name=signal)
                for signal in signals
            ),
            grid_columns=min(3, len(signals)),
            name=quantity.replace("_", " "),
        )
        for quantity, signals in signal_groups.items()
    ]
    plots = rrb.Horizontal(
        rrb.Tabs(*quantity_tabs) if len(quantity_tabs) > 1 else quantity_tabs[0],
        rrb.TextLogView(
            origin="/",
            contents=[f"{label}/phases" for label in episodes],
            name="phase starts",
        ),
        column_shares=[4, 1],
    )
    return rrb.Blueprint(
        rrb.Vertical(rrb.Horizontal(*cameras), plots, row_shares=[2, 3])
        if cameras
        else plots,
        rrb.TimePanel(timeline=ALIGNED_TIMELINE),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


# Bump when the recording's content or layout changes, so cached recordings are rebuilt
RECORDING_VERSION = "2"
# Rows a recording is built from: by episode, and by experiment. Raw videos never change in place
EPISODE_TABLES = (
    ("canonical", "episodes"),
    ("canonical", "frames"),
    ("canonical", "video_refs"),
    ("derived", "phases"),
)
EXPERIMENT_TABLES = (
    ("canonical", "experiments"),
    ("canonical", "signal_dictionary"),
)
# Columns that order these tables' rows, so the hash does not depend on file layout
ROW_ORDER = (
    "experiment_id",
    "episode_id",
    "frame_index",
    "phase_index",
    "camera",
    "column",
    "kind",
)


def resolve_episodes(
    real_episode_id: str = "",
    sim_episode_id: str = "",
    experiment_id: str = "",
) -> dict[str, str]:
    """
    Return the episodes to show, by label.

    One sim episode is shown alone. A real episode gets its closest sim episode, or is shown alone
    if it has none. With no episode, the experiment's top pair is shown.
    """
    if sim_episode_id and not real_episode_id:
        return {"sim": sim_episode_id}
    try:
        real, sim = pick_pair(real_episode_id, sim_episode_id, experiment_id)
    except ValueError:
        if real_episode_id:
            return {"real": real_episode_id}
        raise
    return {"real": real, "sim": sim}


def recording_path(key: str) -> str:
    _, root = store.filesystem()
    return f"{root}/derived/recordings/{key}.rrd"


def rows_digest(layer: str, name: str, column: str, value: str) -> str:
    """Hash of the rows where column = value, independent of how the table stores them."""
    rows = store.open_table(layer, name).to_table(filter=pc.field(column) == value)
    keys = [key for key in ROW_ORDER if key in rows.column_names]
    rows = rows.sort_by([(key, "ascending") for key in keys])
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, rows.schema) as writer:
        writer.write_table(rows)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def recording_key(episodes: dict[str, str], signals: list[str]) -> str:
    """
    Content hash of what a recording shows.

    It changes only when these episodes' rows change, so rewriting other episodes or experiments
    keeps cached recordings valid.
    """
    experiment_id = next(iter(episodes.values())).split("/", 1)[0]
    digests = {
        f"{layer}/{name}/{episode}": rows_digest(layer, name, "episode_id", episode)
        for layer, name in EPISODE_TABLES
        for episode in sorted(episodes.values())
    }
    digests |= {
        f"{layer}/{name}": rows_digest(layer, name, "experiment_id", experiment_id)
        for layer, name in EXPERIMENT_TABLES
    }
    payload = json.dumps(
        {
            "version": RECORDING_VERSION,
            "episodes": episodes,
            "signals": signals,
            "rows": digests,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def build_recording(
    key: str,
    episodes: dict[str, str],
    signals: list[str],
    experiment: dict,
) -> bytes:
    """Build a Rerun recording of one or two episodes, with the sim episode on the real clock."""
    if len(episodes) == 2:
        sim_breaks, real_breaks = phase_breaks(
            read_episode("phases", "derived", episodes["real"]).to_pylist(),
            read_episode("phases", "derived", episodes["sim"]).to_pylist(),
        )
    else:
        sim_breaks, real_breaks = np.array([]), np.array([])
    alignments: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "real": lambda times: times,
        "sim": lambda times: align_times(times, sim_breaks, real_breaks),
    }
    recording = rr.RecordingStream("sim-real-comparison-agent", recording_id=key)
    stream = recording.binary_stream()
    rr.send_blueprint(
        layout(
            episodes,
            signal_quantities(experiment["experiment_id"], signals),
            experiment["cameras"],
        ),
        recording=recording,
    )
    for label, episode_id in episodes.items():
        log_episode(recording, episode_id, label, signals, alignments[label])
    recording.flush()
    data = stream.read()
    if data is None:
        message = "Rerun returned an empty recording"
        raise RuntimeError(message)
    return data


def ensure_recording(episodes: dict[str, str], signals: list[str] | None = None) -> str:
    """Return the key of the recording of these episodes, building and caching it if needed."""
    experiment = episode_experiment(next(iter(episodes.values())))
    signals = signals or experiment["comparison_signals"]
    key = recording_key(episodes, signals)
    filesystem, _ = store.filesystem()
    path = recording_path(key)
    if filesystem.get_file_info(path).type != fs.FileType.NotFound:
        return key
    data = build_recording(key, episodes, signals, experiment)
    # Only a local disk needs folders; on S3 this would write folder markers outside derived/recordings/
    if isinstance(filesystem, fs.LocalFileSystem):
        filesystem.create_dir(path.rsplit("/", 1)[0], recursive=True)
    with filesystem.open_output_stream(path) as output:
        output.write(data)
    return key


def recording_url(key: str) -> str:
    base = os.environ.get("RECORDINGS_URL", "http://localhost:8090")
    return f"{base}/recordings/{key}.rrd"


def viewer_url(key: str) -> str:
    viewer = os.environ.get("VIEWER_URL", "http://localhost:9090")
    return f"{viewer}/?url={quote(recording_url(key), safe='')}"
