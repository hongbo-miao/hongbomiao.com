"""
Read LeRobot v3 datasets.

A dataset has meta/info.json, meta/episodes/*.parquet, data/*.parquet and MP4 videos
that each hold several episodes back to back.

Signal paths are data columns (e.g. observation.state); camera sources are video features
(e.g. observation.images.front). No options.
"""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyarrow import fs

from formats.base import (
    DatasetTables,
    RawEpisode,
    RawVideo,
    ReadContext,
    read_json,
    signal_columns,
)


def read_parquet_folder(filesystem: fs.FileSystem, path: str) -> pa.Table:
    selector = fs.FileSelector(path, recursive=True)
    files = sorted(
        info.path
        for info in filesystem.get_file_info(selector)
        if info.path.endswith(".parquet")
    )
    return pa.concat_tables(
        [pq.read_table(file, filesystem=filesystem) for file in files],
        promote_options="permissive",
    )


def column_values(data: pa.Table, path: str) -> np.ndarray:
    column = data[path]
    if pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type):
        return pc.list_flatten(column).to_numpy(zero_copy_only=False)
    return column.to_numpy()


def read(context: ReadContext) -> DatasetTables:
    filesystem, root = context.filesystem, context.dataset.root
    info = read_json(filesystem, f"{root}/meta/info.json")
    fps = float(info["fps"])
    episode_meta = read_parquet_folder(filesystem, f"{root}/meta/episodes")
    data = read_parquet_folder(filesystem, f"{root}/data").sort_by(
        [("episode_index", "ascending"), ("frame_index", "ascending")],
    )

    episodes = [
        RawEpisode(
            episode_index=int(row["episode_index"]),
            task=row["tasks"][0] if row["tasks"] else "",
            length_frames=int(row["length"]),
            fps=fps,
            attributes={"robot_type": info.get("robot_type", "")},
        )
        for row in episode_meta.select(["episode_index", "tasks", "length"]).to_pylist()
    ]

    frames = pa.table(
        {
            "episode_index": pa.array(data["episode_index"].to_numpy(), pa.int64()),
            "frame_index": pa.array(data["frame_index"].to_numpy(), pa.int64()),
            "t_s": pa.array(data["timestamp"].to_numpy(), pa.float64()),
            **signal_columns(
                context.experiment,
                lambda path: column_values(data, path),
                len(data),
            ),
        },
    )

    videos = []
    for episode in episode_meta.to_pylist():
        for camera in context.experiment.cameras:
            key = camera.source
            feature = info["features"][key]
            video_info = feature.get("info", {})
            relative_path = info["video_path"].format(
                video_key=key,
                chunk_index=episode[f"videos/{key}/chunk_index"],
                file_index=episode[f"videos/{key}/file_index"],
            )
            videos.append(
                RawVideo(
                    episode_index=int(episode["episode_index"]),
                    camera=camera.name,
                    uri=context.to_uri(f"{root}/{relative_path}"),
                    from_s=float(episode[f"videos/{key}/from_timestamp"]),
                    to_s=float(episode[f"videos/{key}/to_timestamp"]),
                    codec=video_info.get("video.codec", ""),
                    width=int(feature["shape"][1]),
                    height=int(feature["shape"][0]),
                    fps=float(video_info.get("video.fps", fps)),
                ),
            )
    return DatasetTables(episodes=episodes, frames=frames, videos=videos)
