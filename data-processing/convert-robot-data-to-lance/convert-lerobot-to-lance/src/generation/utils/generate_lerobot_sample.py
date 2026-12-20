import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

JOINT_NAMES = ["shoulder", "elbow", "wrist"]
VIDEO_KEY = "observation.images.front"
TASKS = ["pick up the cube", "place the cube"]
WIDTH = 64
HEIGHT = 48


def _image(index: int) -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[:, :, 0] = index * 10 % 255
    image[:, index % WIDTH, 1] = 255
    return image


def _write_video(path: Path, frame_count: int, frame_rate_hz: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libsvtav1", rate=frame_rate_hz)
        stream.codec_context.width = WIDTH
        stream.codec_context.height = HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, frame_rate_hz)
        for index in range(frame_count):
            frame = av.VideoFrame.from_ndarray(_image(index), format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, frame_rate_hz)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def write_sample_lerobot(
    root: Path,
    episode_lengths: tuple[int, ...] = (12, 8),
    frame_rate_hz: int = 10,
) -> None:
    """
    Write a tiny LeRobot v3.0 dataset: one data file and one video file shared by all episodes.

    Follows the layout of lerobot/datasets/utils.py and dataset_metadata.py (codebase v3.0).
    """
    total_frames = sum(episode_lengths)
    features = {
        "observation.state": {"dtype": "float32", "shape": [3], "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": [3], "names": {"motors": JOINT_NAMES}},
        VIDEO_KEY: {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 3],
            "names": ["height", "width", "channels"],
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    info = {
        "codebase_version": "v3.0",
        "robot_type": "lekiwi",
        "total_episodes": len(episode_lengths),
        "total_frames": total_frames,
        "total_tasks": len(TASKS),
        "chunks_size": 1000,
        "fps": frame_rate_hz,
        "splits": {"train": f"0:{len(episode_lengths)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta/info.json").write_text(json.dumps(info, indent=2))
    pq.write_table(
        pa.table({"task_index": list(range(len(TASKS))), "task": TASKS}),
        root / "meta/tasks.parquet",
    )

    data_rows: dict[str, list[object]] = {
        key: []
        for key in [
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ]
    }
    episode_rows: list[dict[str, object]] = []
    global_index = 0
    for episode_index, length in enumerate(episode_lengths):
        task_index = episode_index % len(TASKS)
        for frame_index in range(length):
            step = global_index + frame_index
            data_rows["observation.state"].append([0.1 * step, 0.2 * step, 0.3 * step])
            data_rows["action"].append([0.1 * step + 0.05, 0.2 * step, 0.3 * step])
            data_rows["timestamp"].append(frame_index / frame_rate_hz)
            data_rows["frame_index"].append(frame_index)
            data_rows["episode_index"].append(episode_index)
            data_rows["index"].append(step)
            data_rows["task_index"].append(task_index)
        episode_rows.append(
            {
                "episode_index": episode_index,
                "tasks": [TASKS[task_index]],
                "length": length,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": global_index,
                "dataset_to_index": global_index + length,
                f"videos/{VIDEO_KEY}/chunk_index": 0,
                f"videos/{VIDEO_KEY}/file_index": 0,
                f"videos/{VIDEO_KEY}/from_timestamp": global_index / frame_rate_hz,
                f"videos/{VIDEO_KEY}/to_timestamp": (global_index + length)
                / frame_rate_hz,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            },
        )
        global_index += length

    data_path = root / "data/chunk-000/file-000.parquet"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(
                    data_rows["observation.state"],
                    pa.list_(pa.float32()),
                ),
                "action": pa.array(data_rows["action"], pa.list_(pa.float32())),
                "timestamp": pa.array(data_rows["timestamp"], pa.float32()),
                "frame_index": pa.array(data_rows["frame_index"], pa.int64()),
                "episode_index": pa.array(data_rows["episode_index"], pa.int64()),
                "index": pa.array(data_rows["index"], pa.int64()),
                "task_index": pa.array(data_rows["task_index"], pa.int64()),
            },
        ),
        data_path,
    )
    episodes_path = root / "meta/episodes/chunk-000/file-000.parquet"
    episodes_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(episode_rows), episodes_path)
    _write_video(
        root / f"videos/{VIDEO_KEY}/chunk-000/file-000.mp4",
        total_frames,
        frame_rate_hz,
    )
