import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from recording_lance import (
    RecordingLanceWriter,
    SessionContext,
    SessionDetails,
    VideoWriter,
    convert_session,
    decode_encoded_image,
)

logger = logging.getLogger(__name__)

SOURCE_FORMAT = "lerobot_v3"
INFO_PATH = "meta/info.json"
TASKS_PATH = "meta/tasks.parquet"
EPISODES_DIR = "meta/episodes"
# Bookkeeping columns every LeRobot data file has
INDEX_COLUMNS = frozenset(
    {"timestamp", "frame_index", "episode_index", "index", "task_index"},
)
NUMERIC_DTYPES = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "bool",
    },
)
# Half a frame at 1000 frames per second, to absorb float rounding in video timestamps
TIMESTAMP_TOLERANCE_SECONDS = 0.0005


@dataclass(frozen=True)
class LeRobotMetadata:
    info: dict[str, Any]
    tasks: dict[int, str]
    episodes: list[dict[str, Any]]

    @property
    def frame_rate_hz(self) -> float:
        return float(self.info["fps"])

    @property
    def features(self) -> dict[str, dict[str, Any]]:
        return self.info["features"]

    def keys_with_dtype(self, dtypes: set[str] | frozenset[str]) -> list[str]:
        return [
            key
            for key, feature in self.features.items()
            if feature["dtype"] in dtypes and key not in INDEX_COLUMNS
        ]


def _value_names(feature: dict[str, Any]) -> list[str] | None:
    names = feature.get("names")
    if isinstance(names, dict):
        # e.g. {"motors": ["shoulder", "elbow"]}
        names = next(iter(names.values()), None)
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    return None


def load_metadata(input_dir: Path) -> LeRobotMetadata:
    info = json.loads((input_dir / INFO_PATH).read_text())
    version = str(info.get("codebase_version", ""))
    if not version.startswith("v3"):
        msg = f"{input_dir} is LeRobot {version or 'unknown version'}, expected v3.x"
        raise ValueError(msg)
    storage_format = info.get("storage_format")
    if storage_format not in {None, "lerobot"}:
        msg = f"LeRobot storage_format {storage_format!r} is not supported, only the Parquet/MP4 layout"
        raise ValueError(msg)

    tasks: dict[int, str] = {}
    tasks_path = input_dir / TASKS_PATH
    if tasks_path.exists():
        # Written from pandas with the task string as the index, so it comes back as a "task" column
        for row in pq.read_table(tasks_path).to_pylist():
            task = row.get("task") or row.get("__index_level_0__")
            tasks[int(row["task_index"])] = str(task)

    episode_files = sorted((input_dir / EPISODES_DIR).glob("chunk-*/file-*.parquet"))
    episodes = [
        row for path in episode_files for row in pq.read_table(path).to_pylist()
    ]
    episodes.sort(key=lambda episode: episode["episode_index"])
    return LeRobotMetadata(info=info, tasks=tasks, episodes=episodes)


def _column_to_matrix(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    num_rows = len(array)
    while (
        pa.types.is_list(array.type)
        or pa.types.is_large_list(array.type)
        or pa.types.is_fixed_size_list(
            array.type,
        )
    ):
        array = pc.list_flatten(array)
    flat = array.to_numpy(zero_copy_only=False).astype(np.float64)
    return flat.reshape(num_rows, -1) if num_rows else flat.reshape(0, 0)


def _path_in_dataset(input_dir: Path, relative_path: str) -> Path:
    """Resolve a path from info.json, refusing one that points outside the dataset."""
    path = (input_dir / relative_path).resolve()
    if not path.is_relative_to(input_dir.resolve()):
        msg = f"{relative_path!r} from info.json points outside {input_dir}"
        raise ValueError(msg)
    return path


def _seconds_to_ns(seconds: np.ndarray) -> np.ndarray:
    # LeRobot stores timestamps as float32 seconds, so round to whole microseconds to drop float noise
    return np.round(seconds * 1e6).astype(np.int64) * 1_000


class LeRobotConverter:
    def __init__(self, writer: RecordingLanceWriter) -> None:
        self._writer = writer

    def convert(
        self,
        input_dir: Path,
        session_id: str | None = None,
        origin: str | None = None,
        platform_id: str | None = None,
    ) -> str | None:
        """Convert one LeRobot v3 dataset into one session; each LeRobot episode becomes an episode."""
        return convert_session(
            self._writer,
            source_format=SOURCE_FORMAT,
            input_path=input_dir,
            read=lambda context: self._read(input_dir, context),
            session_id=session_id,
            origin=origin,
            platform_id=platform_id,
        )

    def _read(self, input_dir: Path, context: SessionContext) -> SessionDetails:
        metadata = load_metadata(input_dir)
        numeric_keys = metadata.keys_with_dtype(NUMERIC_DTYPES)
        for key in numeric_keys:
            feature = metadata.features[key]
            context.write_signal(key, feature["dtype"], _value_names(feature))

        episodes_by_file: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(
            list,
        )
        for episode in metadata.episodes:
            episodes_by_file[
                (episode["data/chunk_index"], episode["data/file_index"])
            ].append(episode)
        for (chunk_index, file_index), episodes in sorted(episodes_by_file.items()):
            data_path = _path_in_dataset(
                input_dir,
                metadata.info["data_path"].format(
                    chunk_index=chunk_index,
                    file_index=file_index,
                ),
            )
            data = pq.read_table(data_path)
            for episode in episodes:
                rows = data.filter(
                    pc.equal(
                        data.column("episode_index"),
                        int(episode["episode_index"]),
                    ),
                )
                self._convert_episode(context, metadata, episode, rows, numeric_keys)

        for key in metadata.keys_with_dtype({"video"}):
            self._write_video_key(context, input_dir, metadata, key)

        return SessionDetails(
            platform_type=metadata.info.get("robot_type"),
            frame_rate_hz=metadata.frame_rate_hz,
            metadata={
                "codebase_version": metadata.info.get("codebase_version"),
                "features": metadata.features,
                "total_episodes": len(metadata.episodes),
                "tasks": metadata.tasks,
            },
        )

    def _convert_episode(
        self,
        context: SessionContext,
        metadata: LeRobotMetadata,
        episode: dict[str, Any],
        rows: pa.Table,
        numeric_keys: list[str],
    ) -> None:
        episode_index = int(episode["episode_index"])
        timestamp_ns = _seconds_to_ns(
            rows.column("timestamp").to_numpy().astype(np.float64),
        )
        frame_index = rows.column("frame_index").to_numpy().astype(np.int64)

        for key in numeric_keys:
            if key in rows.column_names:
                context.write_timeseries(
                    episode_index,
                    key,
                    timestamp_ns,
                    _column_to_matrix(rows.column(key)),
                    source_frame_index=frame_index,
                )

        for key in metadata.keys_with_dtype({"image"}):
            if key in rows.column_names:
                with context.open_video(episode_index, key) as video:
                    for frame_timestamp_ns, image in zip(
                        timestamp_ns.tolist(),
                        rows.column(key).to_pylist(),
                        strict=True,
                    ):
                        data = image.get("bytes") if isinstance(image, dict) else None
                        if data:
                            video.add_frame(
                                frame_timestamp_ns,
                                decode_encoded_image(data),
                            )

        tasks = episode.get("tasks") or []
        context.write_episode(
            episode_index,
            task="; ".join(tasks) if tasks else None,
            start_timestamp_ns=int(timestamp_ns.min()) if len(timestamp_ns) else None,
            end_timestamp_ns=int(timestamp_ns.max()) if len(timestamp_ns) else None,
            frame_count=int(episode.get("length", len(timestamp_ns))),
        )

    @staticmethod
    def _write_video_key(
        context: SessionContext,
        input_dir: Path,
        metadata: LeRobotMetadata,
        key: str,
    ) -> None:
        """Decode each shared MP4 once, handing its frames to the episode whose time window they fall in."""
        episodes_by_file: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(
            list,
        )
        for episode in metadata.episodes:
            episodes_by_file[
                (
                    episode[f"videos/{key}/chunk_index"],
                    episode[f"videos/{key}/file_index"],
                )
            ].append(
                episode,
            )
        for (chunk_index, file_index), episodes in sorted(episodes_by_file.items()):
            video_path = _path_in_dataset(
                input_dir,
                metadata.info["video_path"].format(
                    video_key=key,
                    chunk_index=chunk_index,
                    file_index=file_index,
                ),
            )
            episodes.sort(
                key=lambda episode: float(episode[f"videos/{key}/from_timestamp"]),
            )
            _split_video_by_episode(context, video_path, key, episodes)


def _split_video_by_episode(
    context: SessionContext,
    video_path: Path,
    key: str,
    episodes: list[dict[str, Any]],
) -> None:
    position = 0
    video: VideoWriter | None = None
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            # Close episodes whose window ended before this frame
            while (
                position < len(episodes)
                and frame.time
                >= float(
                    episodes[position][f"videos/{key}/to_timestamp"],
                )
                - TIMESTAMP_TOLERANCE_SECONDS
            ):
                if video is not None:
                    video.close()
                    video = None
                position += 1
            if position >= len(episodes):
                break
            episode = episodes[position]
            from_s = float(episode[f"videos/{key}/from_timestamp"])
            if frame.time < from_s - TIMESTAMP_TOLERANCE_SECONDS:
                continue
            if video is None:
                video = context.open_video(int(episode["episode_index"]), key)
            timestamp_ns = int(_seconds_to_ns(np.array([frame.time - from_s]))[0])
            video.add_frame(timestamp_ns, frame.to_ndarray(format="rgb24"))
    if video is not None:
        video.close()
