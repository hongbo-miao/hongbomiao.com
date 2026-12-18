"""
Two toy experiments that share the store but nothing else.

toy-lerobot: an arm with a 9-value state vector, two cameras, gripper_cycle phases.
toy-drone: a drone with other signals, no cameras and threshold phases; it keeps arm-only
assumptions out of the generic code.
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

FPS = 30
FRAMES = 240
DRONE_FRAMES = 150
TOY_LEROBOT_ID = "01a286ac-5d92-7220-ac43-f87d930c94f9"
TOY_DRONE_ID = "01a286ac-5d92-7220-ac43-f87e29e9c145"

TOY_LEROBOT = {
    "id": TOY_LEROBOT_ID,
    "name": "toy-lerobot",
    "description": "Toy arm picking a cube",
    "platform": {"name": "toy_arm", "category": "arm"},
    "sources": [
        {
            "name": "fixture",
            "fetch": {"kind": "store", "path": "uploads/toy-lerobot", "version": "v1"},
            "format": "lerobot_v3",
            "datasets": [
                {"domain": "real", "glob": "real/*"},
                {"domain": "sim", "glob": "sim/*"},
            ],
            "splits": [
                {
                    "file": "holdout_eval.json",
                    "key": "holdout_all",
                    "domains": ["real"],
                },
            ],
        },
    ],
    "signals": [
        {
            "column": column,
            "unit": unit,
            "quantity": quantity,
            "description": f"{column} signal",
            "state": {"path": "observation.state", "index": index},
            "command": {"path": "action", "index": index},
        }
        for column, unit, quantity, index in (
            ("shoulder_lift_deg", "deg", "joint_position", 1),
            ("elbow_flex_deg", "deg", "joint_position", 2),
            ("gripper_open_pct", "pct", "actuator", 5),
        )
    ],
    "cameras": [
        {"name": "front", "source": "observation.images.front"},
        {"name": "wrist", "source": "observation.images.wrist"},
    ],
    "labels": {
        "task_family_choices": ["cube", "screw"],
        "variant_pattern": "^paraflex_grab_(.+?)_even",
    },
    "segmentation": {
        "method": "gripper_cycle",
        "params": {
            "gripper_command": "cmd_gripper_open_pct",
            "gripper": "gripper_open_pct",
            "lift": "shoulder_lift_deg",
        },
    },
    "pairing": {
        "signals": ["shoulder_lift_deg", "elbow_flex_deg", "gripper_open_pct"],
        "group_by": "task_family",
    },
    "comparison": {
        "signals": ["shoulder_lift_deg", "gripper_open_pct"],
        "idle_phases": ["rest", "settle"],
    },
}

TOY_DRONE = {
    "id": TOY_DRONE_ID,
    "name": "toy-drone",
    "description": "Toy quadrotor taking off, hovering and landing",
    "platform": {"name": "toy_quad", "category": "drone"},
    "sources": [
        {
            "name": "fixture",
            "fetch": {"kind": "store", "path": "uploads/toy-drone", "version": "v1"},
            "format": "lerobot_v3",
            "datasets": [
                {"domain": "real", "glob": "real/*"},
                {"domain": "sim", "glob": "sim/*"},
            ],
        },
    ],
    "signals": [
        {
            "column": "altitude_m",
            "unit": "m",
            "quantity": "position",
            "description": "Height above the takeoff point",
            "state": {"path": "observation.state", "index": 2},
            "command": {"path": "action", "index": 0},
        },
        {
            "column": "thrust_pct",
            "unit": "pct",
            "quantity": "actuator",
            "description": "Collective thrust",
            "state": {"path": "observation.state", "index": 3},
        },
    ],
    "segmentation": {
        "method": "threshold",
        "params": {
            "signal": "altitude_m",
            "threshold": 0.5,
            "below": "ground",
            "above": "airborne",
        },
    },
    "pairing": {"signals": ["altitude_m"], "group_by": None},
    "comparison": {"signals": ["altitude_m", "thrust_pct"], "idle_phases": ["ground"]},
}

# The assets module builds its experiment partitions on import, so point it at the toys first
EXPERIMENTS_DIR = Path(tempfile.mkdtemp(prefix="experiments-"))
for config in (TOY_LEROBOT, TOY_DRONE):
    (EXPERIMENTS_DIR / f"{config['id']}.yaml").write_text(yaml.safe_dump(config))
os.environ["EXPERIMENTS_DIR"] = str(EXPERIMENTS_DIR)


def pick_episode(open_frame: int, close_frame: int, shift_deg: float) -> np.ndarray:
    """State or action vectors (frames, 9) for one pick: open, reach, close, lift back, rest."""
    vectors = np.zeros((FRAMES, 9), dtype=np.float32)
    frame = np.arange(FRAMES)
    vectors[:, 5] = np.where((frame >= open_frame) & (frame < close_frame), 80.0, 2.0)
    reach = np.clip((frame - open_frame) / 40, 0, 1)
    back = np.clip((frame - close_frame - 30) / 60, 0, 1)
    vectors[:, 1] = -100.0 + 145.0 * reach - 145.0 * back + shift_deg
    vectors[:, 2] = 95.0 - 100.0 * reach + 100.0 * back
    return vectors


def drone_flight(land_frame: int) -> tuple[np.ndarray, np.ndarray]:
    """State (x, y, altitude, thrust) and action (target altitude) for a climb to 2 m, hover, land."""
    frame = np.arange(DRONE_FRAMES)
    climb = np.clip((frame - 20) / 20, 0, 1)
    descend = np.clip((frame - land_frame) / 20, 0, 1)
    altitude = 2.0 * climb * (1 - descend)
    state = np.zeros((DRONE_FRAMES, 4), dtype=np.float32)
    state[:, 2] = altitude
    state[:, 3] = np.where(altitude > 0, 55.0, 0.0)
    return state, altitude[:, None].astype(np.float32)


def write_lerobot_dataset(
    root: Path,
    task: str,
    episodes: list[tuple[np.ndarray, np.ndarray]],
    cameras: tuple[str, ...] = ("front", "wrist"),
) -> None:
    """Write LeRobot v3 files: one (state, action) pair of arrays per episode."""
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    camera_feature = {
        "dtype": "video",
        "shape": [480, 640, 3],
        "info": {"video.codec": "av1", "video.fps": FPS},
    }
    info = {
        "fps": FPS,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            f"observation.images.{camera}": camera_feature for camera in cameras
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))

    rows = []
    data = []
    start_s = 0.0
    for index, (state, action) in enumerate(episodes):
        length = len(state)
        data.append(
            pa.table(
                {
                    "observation.state": pa.array(
                        state.tolist(),
                        pa.list_(pa.float32()),
                    ),
                    "action": pa.array(action.tolist(), pa.list_(pa.float32())),
                    "timestamp": pa.array(np.arange(length) / FPS, pa.float32()),
                    "frame_index": pa.array(np.arange(length), pa.int64()),
                    "episode_index": pa.array([index] * length, pa.int64()),
                },
            ),
        )
        row = {"episode_index": index, "tasks": [task], "length": length}
        for camera in cameras:
            key = f"videos/observation.images.{camera}"
            row |= {
                f"{key}/chunk_index": 0,
                f"{key}/file_index": 0,
                f"{key}/from_timestamp": start_s,
                f"{key}/to_timestamp": start_s + length / FPS,
            }
        start_s += length / FPS
        rows.append(row)
    pq.write_table(
        pa.concat_tables(data),
        root / "data" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(rows),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )


def picks(count: int, shift_deg: float) -> list[tuple[np.ndarray, np.ndarray]]:
    episodes = [pick_episode(20 + i, 100 + i, shift_deg + i) for i in range(count)]
    return [(state, state) for state in episodes]


@pytest.fixture
def experiment_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a local store whose raw layer holds both toy experiments' raw files."""
    monkeypatch.setenv("STORE_URI", str(tmp_path))
    lerobot = tmp_path / "raw" / "uploads" / "toy-lerobot" / "v1"
    write_lerobot_dataset(
        lerobot / "real" / "paraflex-seperate",
        "Grab the cube",
        picks(3, 0.0),
    )
    write_lerobot_dataset(
        lerobot / "sim" / "paraflex_grab_cube_even4_setC_v3",
        "Grab the cube",
        picks(4, 1.0),
    )
    (lerobot / "holdout_eval.json").write_text(json.dumps({"holdout_all": [1]}))
    drone = tmp_path / "raw" / "uploads" / "toy-drone" / "v1"
    task = "Hover at 2 m and land"
    flights = [drone_flight(90 + i) for i in range(2)]
    write_lerobot_dataset(drone / "real" / "field", task, flights, cameras=())
    flights = [drone_flight(100 + i) for i in range(3)]
    write_lerobot_dataset(drone / "sim" / "gazebo", task, flights, cameras=())
    return tmp_path
