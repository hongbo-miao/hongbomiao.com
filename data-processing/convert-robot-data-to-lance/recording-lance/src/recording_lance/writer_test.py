import io
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pytest

from recording_lance.reader import read_clip, read_table, validate_tables
from recording_lance.schemas import TABLE_SCHEMAS, make_episode_id
from recording_lance.session import SessionContext, SessionDetails, convert_session
from recording_lance.writer import Episode, RecordingLanceWriter, Session, Signal


def _frame(index: int, width_px: int = 64, height_px: int = 48) -> np.ndarray:
    image = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    image[:, :, 0] = index * 10 % 255
    image[:, index % width_px, 1] = 255
    return image


def _write_sample(output_dir: Path) -> None:
    with RecordingLanceWriter(output_dir) as writer:
        session_id = "session-a"
        episode_id = make_episode_id(session_id, 0)
        writer.write_episode(
            Episode(
                episode_id=episode_id,
                session_id=session_id,
                episode_index=0,
                start_timestamp_ns=0,
                end_timestamp_ns=12_000_000_000,
            ),
        )
        writer.write_signal(
            Signal(session_id=session_id, signal="joint_pos", value_names=["a", "b"]),
        )
        writer.write_signal(
            Signal(session_id=session_id, signal="joint_pos", value_names=["a", "b"]),
        )
        writer.write_timeseries(
            session_id,
            episode_id,
            "joint_pos",
            timestamp_ns=[0, 100_000_000, 200_000_000],
            values=np.array([[0.0, 1.0], [0.5, 1.5], [1.0, 2.0]]),
            source_frame_index=[0, 1, 2],
        )
        with writer.open_video(session_id, episode_id, "front") as video:
            for index in range(25):
                video.add_frame(index * 500_000_000, _frame(index))
        writer.write_session(
            Session(
                session_id=session_id,
                source_format="mcap",
                source_uri="memory://",
                origin="real_world",
            ),
        )


def test_all_tables_match_shared_schemas(tmp_path: Path) -> None:
    _write_sample(tmp_path)
    validate_tables(tmp_path)
    for table, schema in TABLE_SCHEMAS.items():
        assert read_table(tmp_path, table).schema.names == schema.names, table


def test_signals_are_deduplicated(tmp_path: Path) -> None:
    _write_sample(tmp_path)
    assert read_table(tmp_path, "signals").num_rows == 1


def test_timeseries_values_round_trip(tmp_path: Path) -> None:
    _write_sample(tmp_path)
    timeseries = read_table(tmp_path, "timeseries")
    assert timeseries.column("values").to_pylist() == [
        [0.0, 1.0],
        [0.5, 1.5],
        [1.0, 2.0],
    ]
    assert timeseries.column("source_frame_index").to_pylist() == [0, 1, 2]


def test_video_is_split_into_decodable_keyframe_aligned_segments(
    tmp_path: Path,
) -> None:
    _write_sample(tmp_path)
    segments = read_table(
        tmp_path,
        "video_segments",
        columns=["segment_id", "frame_count", "codec"],
    ).to_pylist()
    # 25 frames at 2 Hz span 12 s: one full 10 s clip, then the rest
    assert [segment["frame_count"] for segment in segments] == [20, 5]
    assert {segment["codec"] for segment in segments} == {"av1"}
    frame_index = read_table(tmp_path, "video_frames").to_pylist()
    assert len(frame_index) == 25
    assert [row["frame_index"] for row in frame_index] == list(range(25))
    for segment in segments:
        rows = [
            row for row in frame_index if row["segment_id"] == segment["segment_id"]
        ]
        assert rows[0]["is_keyframe"]
        # Frames are 0.5 s apart, so every second frame is a keyframe
        assert [row["is_keyframe"] for row in rows] == [
            position % 2 == 0 for position in range(len(rows))
        ]
        clip = read_clip(tmp_path, segment["segment_id"])
        with av.open(io.BytesIO(clip)) as container:
            frames = list(container.decode(video=0))
        assert len(frames) == segment["frame_count"]
        assert frames[0].width == 64


def test_has_session(tmp_path: Path) -> None:
    writer = RecordingLanceWriter(tmp_path)
    assert not writer.has_session("session-a")
    _write_sample(tmp_path)
    assert writer.has_session("session-a")


def test_rejects_unknown_source_format() -> None:
    with pytest.raises(ValueError, match="source_format"):
        Session(session_id="x", source_format="bag", source_uri="x")


def test_values_with_different_lengths() -> None:
    array = pa.array([[1.0], [1.0, 2.0]], pa.list_(pa.float64()))
    assert array.to_pylist() == [[1.0], [1.0, 2.0]]


def test_retry_after_interrupted_conversion_has_no_duplicates(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mcap"
    input_path.touch()
    output_dir = tmp_path / "tables"

    writer = RecordingLanceWriter(output_dir)

    def interrupted(context: SessionContext) -> SessionDetails:
        context.write_timeseries(0, "joint_pos", [0, 1], [[0.0], [1.0]])
        # Rows reach disk before the failure, as when a buffer limit is hit
        writer.flush()
        msg = "decoding failed"
        raise RuntimeError(msg)

    with writer, pytest.raises(RuntimeError):
        convert_session(writer, "mcap", input_path, interrupted)

    def complete(context: SessionContext) -> SessionDetails:
        context.write_timeseries(0, "joint_pos", [0, 1], [[0.0], [1.0]])
        return SessionDetails()

    with RecordingLanceWriter(output_dir) as writer:
        convert_session(writer, "mcap", input_path, complete)
    assert read_table(output_dir, "timeseries").num_rows == 2
