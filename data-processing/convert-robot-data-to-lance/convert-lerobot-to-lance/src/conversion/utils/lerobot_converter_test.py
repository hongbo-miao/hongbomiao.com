import io
from pathlib import Path

import av
import numpy as np
import pytest
from conversion.utils.lerobot_converter import LeRobotConverter, _path_in_dataset
from generation.utils.generate_lerobot_sample import (
    JOINT_NAMES,
    TASKS,
    VIDEO_KEY,
    write_sample_lerobot,
)
from recording_lance import (
    RecordingLanceWriter,
    read_clip,
    read_table,
    validate_tables,
)


@pytest.fixture
def tables_dir(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "sample-lerobot"
    write_sample_lerobot(dataset_dir, episode_lengths=(12, 8), frame_rate_hz=10)
    output_dir = tmp_path / "recording-lance"
    with RecordingLanceWriter(output_dir) as writer:
        assert (
            LeRobotConverter(writer).convert(dataset_dir, origin="real_world")
            == "sample-lerobot"
        )
    validate_tables(output_dir)
    return output_dir


def test_session(tables_dir: Path) -> None:
    session = read_table(tables_dir, "sessions").to_pylist()[0]
    assert session["source_format"] == "lerobot_v3"
    assert session["platform_type"] == "lekiwi"
    assert session["frame_rate_hz"] == 10.0


def test_each_lerobot_episode_becomes_an_episode(tables_dir: Path) -> None:
    episodes = read_table(tables_dir, "episodes").to_pylist()
    assert [episode["episode_id"] for episode in episodes] == [
        "sample-lerobot/000000",
        "sample-lerobot/000001",
    ]
    assert [episode["frame_count"] for episode in episodes] == [12, 8]
    assert [episode["task"] for episode in episodes] == TASKS
    assert episodes[1]["start_timestamp_ns"] == 0
    assert episodes[1]["end_timestamp_ns"] == 700_000_000


def test_state_and_action_signals(tables_dir: Path) -> None:
    signals = {
        row["signal"]: row for row in read_table(tables_dir, "signals").to_pylist()
    }
    assert set(signals) == {"observation.state", "action"}
    assert signals["observation.state"]["value_names"] == JOINT_NAMES
    assert signals["action"]["value_names"] == JOINT_NAMES

    timeseries = read_table(tables_dir, "timeseries").to_pylist()
    second_episode_state = [
        row
        for row in timeseries
        if row["signal"] == "observation.state"
        and row["episode_id"] == "sample-lerobot/000001"
    ]
    assert len(second_episode_state) == 8
    # Global step 12 is the first frame of episode 1
    assert second_episode_state[0]["values"] == pytest.approx([1.2, 2.4, 3.6], rel=1e-6)
    assert second_episode_state[0]["source_frame_index"] == 0


def test_video_is_cut_per_episode(tables_dir: Path) -> None:
    frame_index = read_table(tables_dir, "video_frames").to_pylist()
    episode_1 = [
        row for row in frame_index if row["episode_id"] == "sample-lerobot/000001"
    ]
    assert len(episode_1) == 8
    assert [row["timestamp_ns"] for row in episode_1] == [
        i * 100_000_000 for i in range(8)
    ]
    assert {row["camera"] for row in frame_index} == {VIDEO_KEY}

    # The first frame of episode 1 is source frame 12, whose red channel is 120
    clip = read_clip(tables_dir, episode_1[0]["segment_id"])
    with av.open(io.BytesIO(clip)) as container:
        first = next(container.decode(video=0)).to_ndarray(format="rgb24")
    assert abs(int(np.median(first[:, :, 0])) - 120) <= 8


def test_paths_outside_dataset_are_rejected(tmp_path: Path) -> None:
    assert (
        _path_in_dataset(tmp_path, "videos/a.mp4")
        == (tmp_path / "videos/a.mp4").resolve()
    )
    for path in ("../secret.mp4", "/etc/hosts"):
        with pytest.raises(ValueError, match="outside"):
            _path_in_dataset(tmp_path, path)
