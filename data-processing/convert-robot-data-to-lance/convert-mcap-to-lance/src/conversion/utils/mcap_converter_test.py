from pathlib import Path

import pytest
from conversion.utils.mcap_converter import McapConverter, _align_to_names
from generation.utils.generate_mcap_sample import (
    JOINT_NAMES,
    START_NS,
    write_sample_mcap,
)
from recording_lance import (
    RecordingLanceWriter,
    read_table,
    validate_tables,
)


@pytest.fixture
def tables_dir(tmp_path: Path) -> Path:
    input_path = tmp_path / "sample.mcap"
    # 2 Hz, so 30 frames span 15 s and fill more than one 10 s clip
    write_sample_mcap(input_path, frame_count=30, frame_rate_hz=2)
    output_dir = tmp_path / "recording-lance"
    with RecordingLanceWriter(output_dir) as writer:
        session_id = McapConverter(writer).convert(input_path, origin="simulation")
    assert session_id == "sample"
    validate_tables(output_dir)
    return output_dir


def test_session_and_episode(tables_dir: Path) -> None:
    sessions = read_table(tables_dir, "sessions").to_pylist()
    assert len(sessions) == 1
    assert sessions[0]["source_format"] == "mcap"
    assert sessions[0]["origin"] == "simulation"
    assert sessions[0]["start_timestamp_ns"] == START_NS
    episodes = read_table(tables_dir, "episodes").to_pylist()
    assert [episode["episode_id"] for episode in episodes] == ["sample/000000"]


def test_joint_states_become_named_signals(tables_dir: Path) -> None:
    signals = {
        row["signal"]: row for row in read_table(tables_dir, "signals").to_pylist()
    }
    assert signals["/joint_states/position"]["value_names"] == JOINT_NAMES
    assert (
        signals["/joint_states/position"]["source_message_type"]
        == "sensor_msgs/msg/JointState"
    )
    assert "/odom/pose/x" in signals
    # Empty arrays and headers carry no measurements
    assert "/joint_states/effort" not in signals
    assert not any("header" in signal for signal in signals)

    timeseries = read_table(tables_dir, "timeseries").to_pylist()
    positions = [row for row in timeseries if row["signal"] == "/joint_states/position"]
    assert len(positions) == 30
    assert positions[2]["values"] == pytest.approx([0.2, 0.4, 0.6])
    assert positions[2]["timestamp_ns"] == START_NS + 2 * 500_000_000


def test_camera_becomes_video_segments(tables_dir: Path) -> None:
    segments = read_table(
        tables_dir,
        "video_segments",
        columns=["camera", "frame_count", "width_px", "height_px"],
    ).to_pylist()
    assert {segment["camera"] for segment in segments} == {"/camera/front/compressed"}
    assert [segment["frame_count"] for segment in segments] == [20, 10]
    assert (segments[0]["width_px"], segments[0]["height_px"]) == (64, 48)
    frame_index = read_table(tables_dir, "video_frames").to_pylist()
    assert [row["timestamp_ns"] for row in frame_index] == [
        START_NS + i * 500_000_000 for i in range(30)
    ]


def test_converting_twice_skips_existing_session(tmp_path: Path) -> None:
    input_path = tmp_path / "sample.mcap"
    write_sample_mcap(input_path, frame_count=3)
    output_dir = tmp_path / "recording-lance"
    with RecordingLanceWriter(output_dir) as writer:
        assert McapConverter(writer).convert(input_path) == "sample"
    with RecordingLanceWriter(output_dir) as writer:
        assert McapConverter(writer).convert(input_path) is None
    assert read_table(output_dir, "sessions").num_rows == 1


def test_reordered_names_are_aligned() -> None:
    first_names = ["shoulder", "elbow"]
    assert _align_to_names("s", [2.0, 1.0], ["elbow", "shoulder"], first_names) == [
        1.0,
        2.0,
    ]
    assert _align_to_names("s", [1.0, 2.0], ["wrist", "elbow"], first_names) is None
