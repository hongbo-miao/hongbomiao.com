"""
Clients hand the library the same data in different forms. The tables must not depend on the form.

Each test writes one recording three ways, as three converters might, and compares the rows.
"""

import io
from collections.abc import Callable
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.compute as pc
from PIL import Image

from recording_lance.images import decode_encoded_image, raw_image_to_rgb
from recording_lance.reader import read_clip, read_table, validate_tables
from recording_lance.session import SessionContext, SessionDetails, convert_session
from recording_lance.writer import RecordingLanceWriter

NUM_FRAMES = 20
# 0.6 s apart, so 20 frames span more than one 10 s clip
PERIOD_NS = 600_000_000
WIDTH_PX = 63
HEIGHT_PX = 47
SIGNAL = "joint_pos"
CAMERA = "front"
# Multiples of 0.25 survive float32 exactly
VALUES = [[0.25 * index, -0.5 * index, 1.0] for index in range(NUM_FRAMES)]
TIMESTAMPS = [index * PERIOD_NS for index in range(NUM_FRAMES)]
SOURCE_FORMATS = ["lerobot_v3", "mcap", "rrd"]


def _frame(index: int) -> np.ndarray:
    rng = np.random.default_rng(index)
    return rng.integers(0, 255, (HEIGHT_PX, WIDTH_PX, 3), dtype=np.uint8)


def _write_sessions(
    tmp_path: Path,
    clients: list[Callable[[SessionContext], None]],
) -> Path:
    output_dir = tmp_path / "recording-lance"
    with RecordingLanceWriter(output_dir) as writer:
        for index, (client, source_format) in enumerate(
            zip(clients, SOURCE_FORMATS, strict=True),
        ):
            input_path = tmp_path / f"client-{index}.bin"
            input_path.touch()

            def read(context: SessionContext, client: Any = client) -> SessionDetails:  # noqa: ANN401
                client(context)
                context.write_episode(
                    0,
                    start_timestamp_ns=TIMESTAMPS[0],
                    end_timestamp_ns=TIMESTAMPS[-1],
                )
                return SessionDetails()

            convert_session(writer, source_format, input_path, read)
    validate_tables(output_dir)
    return output_dir


def _rows(
    output_dir: Path,
    table: str,
    session_id: str,
    columns: list[str],
) -> list[dict[str, Any]]:
    rows = read_table(output_dir, table)
    rows = rows.filter(pc.equal(rows.column("session_id"), session_id))
    return sorted(
        rows.select(columns).to_pylist(),
        key=lambda row: (row.get("timestamp_ns") or 0, str(row)),
    )


def _session_ids(output_dir: Path) -> list[str]:
    return sorted(read_table(output_dir, "sessions").column("session_id").to_pylist())


def test_value_forms_give_same_timeseries(tmp_path: Path) -> None:
    def float64_matrix(context: SessionContext) -> None:
        context.write_signal(SIGNAL, value_names=["a", "b", "c"])
        context.write_timeseries(
            0,
            SIGNAL,
            TIMESTAMPS,
            np.array(VALUES, dtype=np.float64),
        )

    def list_rows_in_chunks(context: SessionContext) -> None:
        context.write_signal(SIGNAL, value_names=["a", "b", "c"])
        for start in range(0, NUM_FRAMES, 6):
            context.write_timeseries(
                0,
                SIGNAL,
                TIMESTAMPS[start : start + 6],
                VALUES[start : start + 6],
            )

    def float32_matrix_reversed(context: SessionContext) -> None:
        context.write_timeseries(
            0,
            SIGNAL,
            np.array(TIMESTAMPS[::-1], dtype=np.int64),
            np.array(VALUES[::-1], dtype=np.float32),
        )
        context.write_signal(SIGNAL, value_names=["a", "b", "c"])

    output_dir = _write_sessions(
        tmp_path,
        [float64_matrix, list_rows_in_chunks, float32_matrix_reversed],
    )
    session_ids = _session_ids(output_dir)
    for table, columns in [
        (
            "timeseries",
            ["episode_id", "signal", "timestamp_ns", "source_frame_index", "values"],
        ),
        ("signals", ["signal", "value_names"]),
        ("episodes", ["episode_index", "start_timestamp_ns", "end_timestamp_ns"]),
    ]:
        rows = [
            _rows(output_dir, table, session_id, columns) for session_id in session_ids
        ]
        for row_set in rows:
            for row in row_set:
                row.pop("episode_id", None)
        assert rows[0] == rows[1] == rows[2], table
    assert (
        _rows(output_dir, "timeseries", session_ids[0], ["values"])[0]["values"]
        == VALUES[0]
    )


def test_image_forms_give_same_video(tmp_path: Path) -> None:
    def rgb_arrays(context: SessionContext) -> None:
        with context.open_video(0, CAMERA) as video:
            for index, timestamp_ns in enumerate(TIMESTAMPS):
                video.add_frame(timestamp_ns, _frame(index))

    def raw_bgr_bytes(context: SessionContext) -> None:
        with context.open_video(0, CAMERA) as video:
            for index, timestamp_ns in enumerate(TIMESTAMPS):
                data = _frame(index)[:, :, ::-1].tobytes()
                video.add_frame(
                    timestamp_ns,
                    raw_image_to_rgb(data, WIDTH_PX, HEIGHT_PX, "bgr8"),
                )

    def png_bytes(context: SessionContext) -> None:
        with context.open_video(0, CAMERA) as video:
            for index, timestamp_ns in enumerate(TIMESTAMPS):
                buffer = io.BytesIO()
                Image.fromarray(_frame(index)).save(buffer, format="PNG")
                video.add_frame(timestamp_ns, decode_encoded_image(buffer.getvalue()))

    output_dir = _write_sessions(tmp_path, [rgb_arrays, raw_bgr_bytes, png_bytes])
    session_ids = _session_ids(output_dir)
    frame_columns = [
        "camera",
        "frame_index",
        "timestamp_ns",
        "frame_index_in_segment",
        "presentation_timestamp_us",
        "is_keyframe",
    ]
    frame_rows = [
        _rows(output_dir, "video_frames", session_id, frame_columns)
        for session_id in session_ids
    ]
    assert frame_rows[0] == frame_rows[1] == frame_rows[2]
    assert [row["timestamp_ns"] for row in frame_rows[0]] == TIMESTAMPS

    segment_columns = [
        "segment_id",
        "segment_index",
        "frame_count",
        "codec",
        "width_px",
        "height_px",
    ]
    decoded = []
    for session_id in session_ids:
        segments = sorted(
            _rows(output_dir, "video_segments", session_id, segment_columns),
            key=lambda row: row["segment_index"],
        )
        assert [(row["width_px"], row["height_px"]) for row in segments] == [
            (WIDTH_PX, HEIGHT_PX),
        ] * len(segments)
        frames: list[np.ndarray] = []
        for segment in segments:
            with av.open(
                io.BytesIO(read_clip(output_dir, segment["segment_id"])),
            ) as container:
                frames.extend(
                    frame.to_ndarray(format="rgb24")
                    for frame in container.decode(video=0)
                )
        decoded.append(np.stack(frames))
    assert len(decoded[0]) == NUM_FRAMES
    assert np.array_equal(decoded[0], decoded[1])
    assert np.array_equal(decoded[0], decoded[2])
