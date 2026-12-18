"""
A small store with two experiments, written straight to Lance tables.

The pipeline owns how these tables are built; the service only reads them, so the tests write the
columns the service reads and nothing more.
"""

from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest

DRONE_ID = "01a286ac-5d92-7220-ac43-f87e29e9c145"
CAR_ID = "01a286ac-5d92-7220-ac43-f87d930c94f9"
FPS = 10
FRAMES = 50


def episode_id(experiment_id: str, domain: str, index: int) -> str:
    return f"{experiment_id}/{domain}/field/ep_{index:04d}"


def write(root: Path, layer: str, name: str, table: pa.Table) -> None:
    lance.write_dataset(table, str(root / layer / f"{name}.lance"), mode="overwrite")


def experiment_rows(experiment_id: str, name: str) -> dict[str, list]:
    episodes = [episode_id(experiment_id, domain, 0) for domain in ("real", "sim")]
    t_s = np.arange(FRAMES) / FPS
    return {
        "experiments": [
            {
                "experiment_id": experiment_id,
                "name": name,
                "cameras": [],
                "comparison_signals": ["altitude_m"],
            },
        ],
        "signal_dictionary": [
            {
                "experiment_id": experiment_id,
                "column": "altitude_m",
                "kind": "state",
                "quantity": "position",
            },
        ],
        "episodes": [
            {"experiment_id": experiment_id, "episode_id": episode}
            for episode in episodes
        ],
        "frames": [
            {
                "experiment_id": experiment_id,
                "episode_id": episode,
                "frame_index": index,
                "t_s": float(t_s[index]),
                "altitude_m": float(np.sin(t_s[index]) + offset),
            }
            for episode, offset in zip(episodes, (0.0, 0.2), strict=True)
            for index in range(FRAMES)
        ],
        "phases": [
            {
                "experiment_id": experiment_id,
                "episode_id": episode,
                "phase_index": phase_index,
                "phase": phase,
                "t0_s": t0_s,
                "t1_s": t1_s,
            }
            for episode, scale in zip(episodes, (1.0, 0.8), strict=True)
            for phase_index, (phase, t0_s, t1_s) in enumerate(
                (("climb", 0.0, 2.0 * scale), ("hover", 2.0 * scale, 4.9 * scale)),
            )
        ],
        "pairs": [
            {
                "experiment_id": experiment_id,
                "real_episode_id": episodes[0],
                "sim_episode_id": episodes[1],
                "rank": 1,
                "trajectory_rmse": 0.2,
            },
        ],
    }


VIDEO_REFS_SCHEMA = pa.schema(
    [
        ("experiment_id", pa.string()),
        ("episode_id", pa.string()),
        ("camera", pa.string()),
        ("uri", pa.string()),
        ("from_s", pa.float64()),
        ("to_s", pa.float64()),
    ],
)
LAYERS = {
    "experiments": "canonical",
    "signal_dictionary": "canonical",
    "episodes": "canonical",
    "frames": "canonical",
    "phases": "derived",
    "pairs": "derived",
}


def write_store(root: Path, experiments: list[dict[str, list]]) -> None:
    for name, layer in LAYERS.items():
        rows = [row for experiment in experiments for row in experiment[name]]
        write(root, layer, name, pa.Table.from_pylist(rows))
    write(root, "canonical", "video_refs", VIDEO_REFS_SCHEMA.empty_table())


@pytest.fixture
def store_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STORE_URI", str(tmp_path))
    write_store(
        tmp_path,
        [experiment_rows(DRONE_ID, "toy-drone"), experiment_rows(CAR_ID, "toy-car")],
    )
    return tmp_path
