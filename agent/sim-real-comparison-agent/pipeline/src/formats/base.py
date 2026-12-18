"""
What every format reader returns, and the parts shared by all readers.

A reader turns one dataset folder (one domain, as matched by the source's dataset rules)
into RawEpisodes, a frames table and video references. The canonical asset then adds the
experiment-wide columns: ids, domain, labels and splits.
"""

import fnmatch
import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
from experiments import COMMAND_PREFIX, Experiment, Location, Source
from pyarrow import fs


@dataclass(frozen=True)
class DatasetFolder:
    domain: str
    name: str  # folder path relative to the source root, e.g. sim/paraflex_grab_cube_v3
    root: str  # absolute path on the store filesystem


@dataclass
class ReadContext:
    experiment: Experiment
    source: Source
    dataset: DatasetFolder
    filesystem: fs.FileSystem
    to_uri: Callable[[str], str]


@dataclass
class RawEpisode:
    episode_index: int
    task: str
    length_frames: int
    fps: float
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass
class RawVideo:
    episode_index: int
    camera: str
    uri: str
    from_s: float
    to_s: float
    codec: str
    width: int
    height: int
    fps: float


@dataclass
class DatasetTables:
    episodes: list[RawEpisode]
    # episode_index, frame_index, t_s and one column per experiment signal
    frames: pa.Table
    videos: list[RawVideo]


def find_dataset_folders(
    filesystem: fs.FileSystem,
    source_root: str,
    source: Source,
) -> list[DatasetFolder]:
    """Folders matching each dataset rule, walking one path segment at a time."""
    found: list[DatasetFolder] = []
    for rule in source.datasets:
        candidates = [""]
        for segment in rule.glob.strip("/").split("/"):
            next_candidates: list[str] = []
            for relative in candidates:
                base = f"{source_root}/{relative}".rstrip("/")
                if filesystem.get_file_info(base).type != fs.FileType.Directory:
                    continue
                next_candidates.extend(
                    f"{relative}/{info.base_name}".lstrip("/")
                    for info in filesystem.get_file_info(fs.FileSelector(base))
                    if info.type == fs.FileType.Directory
                    and fnmatch.fnmatchcase(info.base_name, segment)
                )
            candidates = next_candidates
        found.extend(
            DatasetFolder(rule.domain, relative, f"{source_root}/{relative}")
            for relative in candidates
        )
    return sorted(found, key=lambda folder: (folder.domain, folder.name))


def read_json(filesystem: fs.FileSystem, path: str) -> dict:
    with filesystem.open_input_stream(path) as stream:
        return json.loads(stream.read())


def matrix(values: np.ndarray, location: Location, frames: int) -> np.ndarray:
    """Take one signal out of a raw field: a scalar per frame, or one index of a vector."""
    array = np.asarray(values).reshape(frames, -1)
    if location.index is None:
        if array.shape[1] != 1:
            message = f"{location.path} is a vector; give the index of the signal"
            raise ValueError(message)
        return array[:, 0]
    if location.index >= array.shape[1]:
        message = (
            f"{location.path} has {array.shape[1]} values, no index {location.index}"
        )
        raise ValueError(message)
    return array[:, location.index]


def signal_columns(
    experiment: Experiment,
    read_field: Callable[[str], np.ndarray],
    frames: int,
) -> dict[str, pa.Array]:
    """Build one float32 column per experiment signal, reading each raw field once."""
    cache: dict[str, np.ndarray] = {}

    def field_values(path: str) -> np.ndarray:
        if path not in cache:
            cache[path] = read_field(path)
        return cache[path]

    columns = {}
    for signal in experiment.signals:
        locations = [(signal.column, signal.state)]
        if signal.command is not None:
            locations.append((COMMAND_PREFIX + signal.column, signal.command))
        for column, location in locations:
            values = matrix(field_values(location.path), location, frames)
            columns[column] = pa.array(values.astype(np.float32))
    return columns
