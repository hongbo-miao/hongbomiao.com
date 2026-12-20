from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from conversion.utils import rrd_converter
from conversion.utils.rrd_converter import RrdConverter, _CameraFrame, _CameraStream
from generation.utils.generate_rrd_sample import (
    JOINT_NAMES,
    START_NS,
    TIMELINE,
    write_sample_rrd,
)
from recording_lance import (
    RecordingLanceWriter,
    VideoWriter,
    read_table,
    validate_tables,
)


@pytest.fixture
def tables_dir(tmp_path: Path) -> Path:
    input_path = tmp_path / "sample.rrd"
    write_sample_rrd(input_path, frame_count=30, frame_rate_hz=10)
    output_dir = tmp_path / "recording-lance"
    with RecordingLanceWriter(output_dir) as writer:
        assert (
            RrdConverter(writer, timeline=TIMELINE).convert(
                input_path,
                origin="real_world",
            )
            == "sample"
        )
    validate_tables(output_dir)
    return output_dir


def test_session_and_episode(tables_dir: Path) -> None:
    session = read_table(tables_dir, "sessions").to_pylist()[0]
    assert session["source_format"] == "rrd"
    assert session["recording_id"] == "sample-recording"
    assert session["start_timestamp_ns"] == START_NS
    assert session["end_timestamp_ns"] == START_NS + 29 * 100_000_000
    assert read_table(tables_dir, "episodes").num_rows == 1


def test_scalars_and_points_become_signals(tables_dir: Path) -> None:
    signals = {
        row["signal"]: row for row in read_table(tables_dir, "signals").to_pylist()
    }
    assert set(signals) == {
        "/robot/joint_pos:Scalars:scalars",
        "/robot/end_effector:Points3D:positions",
    }
    assert signals["/robot/joint_pos:Scalars:scalars"]["value_names"] == JOINT_NAMES

    timeseries = read_table(tables_dir, "timeseries").to_pylist()
    joints = [
        row for row in timeseries if row["signal"] == "/robot/joint_pos:Scalars:scalars"
    ]
    assert len(joints) == 30
    assert joints[2]["values"] == pytest.approx([0.2, 0.4, 0.6])
    points = [
        row
        for row in timeseries
        if row["signal"] == "/robot/end_effector:Points3D:positions"
    ]
    assert points[1]["values"] == pytest.approx([0.01, 0.0, 0.5])


def test_encoded_and_raw_images_become_video(tables_dir: Path) -> None:
    segments = read_table(
        tables_dir,
        "video_segments",
        columns=["camera", "frame_count", "width_px"],
    ).to_pylist()
    assert {segment["camera"] for segment in segments} == {
        "/camera/front",
        "/camera/wrist",
    }
    for camera in ("/camera/front", "/camera/wrist"):
        assert (
            sum(
                segment["frame_count"]
                for segment in segments
                if segment["camera"] == camera
            )
            == 30
        )
    assert {segment["width_px"] for segment in segments} == {64}


def test_sequence_timeline_is_rejected(tmp_path: Path) -> None:
    input_path = tmp_path / "sample.rrd"
    write_sample_rrd(input_path, frame_count=2)
    with (
        RecordingLanceWriter(tmp_path / "recording-lance") as writer,
        pytest.raises(ValueError, match="sequence"),
    ):
        RrdConverter(writer, timeline="frame").convert(input_path)


class _RecordingVideo:
    def __init__(self) -> None:
        self.timestamps: list[int] = []

    def add_frame(self, timestamp_ns: int, image: np.ndarray) -> None:  # noqa: ARG002
        self.timestamps.append(timestamp_ns)

    def close(self) -> None:
        pass


def test_camera_stream_reorders_within_window() -> None:
    video = _RecordingVideo()
    stream = _CameraStream("/camera", cast("VideoWriter", video))
    image = np.zeros((2, 2), dtype=np.uint8)
    raw_format: dict[str, Any] = {"width": 2, "height": 2, "color_model": 1}
    order = [1, 0, 3, 2, *range(4, 40)]
    for index in order:
        stream.add(
            _CameraFrame(
                timestamp_ns=index,
                raw=image.tobytes(),
                raw_format=raw_format,
            ),
        )
    # Far too late to place: everything before it is already encoded
    stream.add(_CameraFrame(timestamp_ns=0, raw=image.tobytes(), raw_format=raw_format))
    stream.close()
    assert video.timestamps == list(range(40))
    assert stream.dropped_frame_count == 1


def test_signals_are_written_in_bounded_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rrd_converter, "MAX_BUFFERED_ROWS_PER_SIGNAL", 4)
    input_path = tmp_path / "sample.rrd"
    write_sample_rrd(input_path, frame_count=30, frame_rate_hz=10)
    output_dir = tmp_path / "recording-lance"
    with RecordingLanceWriter(output_dir) as writer:
        RrdConverter(writer, timeline=TIMELINE).convert(input_path)
    timeseries = read_table(output_dir, "timeseries").to_pylist()
    joints = sorted(
        row["timestamp_ns"]
        for row in timeseries
        if row["signal"] == "/robot/joint_pos:Scalars:scalars"
    )
    assert joints == [START_NS + index * 100_000_000 for index in range(30)]
    signals = read_table(output_dir, "signals").to_pylist()
    assert len(signals) == 2
