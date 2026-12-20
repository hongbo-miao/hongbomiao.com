import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from recording_lance._core import build_timeseries_batch
from recording_lance.schemas import (
    EPISODES_TABLE,
    ORIGINS,
    SCHEMA_VERSION,
    SESSIONS_TABLE,
    SIGNALS_TABLE,
    SOURCE_FORMATS,
    TABLE_SCHEMAS,
    TIMESERIES_TABLE,
    VIDEO_FRAMES_TABLE,
    VIDEO_SEGMENTS_TABLE,
)
from recording_lance.video import (
    EncodedSegment,
    SegmentedVideoEncoder,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Session:
    session_id: str
    source_format: str
    source_uri: str
    origin: str | None = None
    platform_id: str | None = None
    platform_type: str | None = None
    recording_id: str | None = None
    frame_rate_hz: float | None = None
    start_timestamp_ns: int | None = None
    end_timestamp_ns: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_format not in SOURCE_FORMATS:
            msg = f"source_format must be one of {sorted(SOURCE_FORMATS)}, got {self.source_format!r}"
            raise ValueError(msg)
        if self.origin is not None and self.origin not in ORIGINS:
            msg = f"origin must be one of {sorted(ORIGINS)}, got {self.origin!r}"
            raise ValueError(msg)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    session_id: str
    episode_index: int
    task: str | None = None
    start_timestamp_ns: int | None = None
    end_timestamp_ns: int | None = None
    frame_count: int | None = None


@dataclass(frozen=True)
class Signal:
    session_id: str
    signal: str
    source_message_type: str | None = None
    value_names: list[str] | None = None


class VideoWriter:
    """Encode one camera of one episode and hand finished clips to the RecordingLanceWriter."""

    def __init__(
        self,
        writer: "RecordingLanceWriter",
        session_id: str,
        episode_id: str,
        camera: str,
    ) -> None:
        self._writer = writer
        self._session_id = session_id
        self._episode_id = episode_id
        self._camera = camera
        self._encoder = SegmentedVideoEncoder()
        self._segment_index = 0
        self._frame_index = 0

    def add_frame(self, timestamp_ns: int, image: np.ndarray) -> None:
        segment = self._encoder.add_frame(timestamp_ns, image)
        if segment is not None:
            self._write(segment)

    def close(self) -> None:
        segment = self._encoder.finish()
        if segment is not None:
            self._write(segment)

    def _write(self, segment: EncodedSegment) -> None:
        segment_id = f"{self._episode_id}/{self._camera}/{self._segment_index:06d}"
        self._writer.append_video_segment(
            segment_id=segment_id,
            session_id=self._session_id,
            episode_id=self._episode_id,
            camera=self._camera,
            segment_index=self._segment_index,
            first_frame_index=self._frame_index,
            segment=segment,
        )
        self._segment_index += 1
        self._frame_index += len(segment.frames)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()


class RecordingLanceWriter:
    """
    Append rows to the recording Lance tables under one directory.

    Rows are buffered and appended in batches. Each table is a separate Lance dataset at
    `{output_dir}/{table}.lance`.
    """

    def __init__(
        self,
        output_dir: Path | str,
        max_buffered_rows: int = 200_000,
        max_buffered_video_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.output_dir = Path(output_dir)
        self._max_buffered_rows = max_buffered_rows
        self._max_buffered_video_bytes = max_buffered_video_bytes
        self._buffers: dict[str, list[pa.RecordBatch]] = {
            name: [] for name in TABLE_SCHEMAS
        }
        self._buffered_rows: dict[str, int] = dict.fromkeys(TABLE_SCHEMAS, 0)
        self._buffered_video_bytes = 0
        self._written_signals: set[tuple[str, str]] = set()

    def table_uri(self, table: str) -> str:
        return str(self.output_dir / f"{table}.lance")

    def has_session(self, session_id: str) -> bool:
        uri = self.table_uri(SESSIONS_TABLE)
        if not Path(uri).exists():
            return False
        dataset = lance.dataset(uri)
        matches = dataset.to_table(
            columns=["session_id"],
            filter=pc.field("session_id") == session_id,
        )
        return matches.num_rows > 0

    def remove_incomplete_session(self, session_id: str) -> None:
        """Delete rows an interrupted conversion already saved, since its session row was never written."""
        escaped = session_id.replace("'", "''")
        for table in TABLE_SCHEMAS:
            uri = self.table_uri(table)
            if table != SESSIONS_TABLE and Path(uri).exists():
                lance.dataset(uri).delete(f"session_id = '{escaped}'")

    def write_session(self, session: Session) -> None:
        row = {
            "session_id": session.session_id,
            "source_format": session.source_format,
            "source_uri": session.source_uri,
            "origin": session.origin,
            "platform_id": session.platform_id,
            "platform_type": session.platform_type,
            "recording_id": session.recording_id,
            "frame_rate_hz": session.frame_rate_hz,
            "start_timestamp_ns": session.start_timestamp_ns,
            "end_timestamp_ns": session.end_timestamp_ns,
            "schema_version": SCHEMA_VERSION,
            "ingested_at": datetime.now(tz=UTC),
            "metadata_json": json.dumps(session.metadata, sort_keys=True, default=str),
        }
        self._append_rows(SESSIONS_TABLE, [row])

    def write_episode(self, episode: Episode) -> None:
        self._append_rows(
            EPISODES_TABLE,
            [
                {
                    "episode_id": episode.episode_id,
                    "session_id": episode.session_id,
                    "episode_index": episode.episode_index,
                    "task": episode.task,
                    "start_timestamp_ns": episode.start_timestamp_ns,
                    "end_timestamp_ns": episode.end_timestamp_ns,
                    "frame_count": episode.frame_count,
                },
            ],
        )

    def write_signal(self, signal: Signal) -> None:
        key = (signal.session_id, signal.signal)
        if key in self._written_signals:
            return
        self._written_signals.add(key)
        self._append_rows(
            SIGNALS_TABLE,
            [
                {
                    "session_id": signal.session_id,
                    "signal": signal.signal,
                    "source_message_type": signal.source_message_type,
                    "value_names": signal.value_names,
                },
            ],
        )

    def write_timeseries(
        self,
        session_id: str,
        episode_id: str,
        signal: str,
        timestamp_ns: Sequence[int] | np.ndarray,
        values: Sequence[Sequence[float]] | np.ndarray,
        source_frame_index: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        """Write one signal. `values` has one row per timestamp; rows may differ in length."""
        timestamps = np.asarray(timestamp_ns, dtype=np.int64)
        if len(timestamps) == 0:
            return
        batch = build_timeseries_batch(
            TABLE_SCHEMAS[TIMESERIES_TABLE],
            session_id,
            episode_id,
            signal,
            timestamps,
            _values_for_rust(values),
            source_frame_index=None
            if source_frame_index is None
            else np.asarray(source_frame_index, dtype=np.int64),
        )
        self._append_batch(TIMESERIES_TABLE, batch)

    def open_video(self, session_id: str, episode_id: str, camera: str) -> VideoWriter:
        return VideoWriter(self, session_id, episode_id, camera)

    def append_video_segment(
        self,
        segment_id: str,
        session_id: str,
        episode_id: str,
        camera: str,
        segment_index: int,
        first_frame_index: int,
        segment: EncodedSegment,
    ) -> None:
        self._append_rows(
            VIDEO_SEGMENTS_TABLE,
            [
                {
                    "segment_id": segment_id,
                    "session_id": session_id,
                    "episode_id": episode_id,
                    "camera": camera,
                    "segment_index": segment_index,
                    "start_timestamp_ns": segment.start_timestamp_ns,
                    "end_timestamp_ns": segment.end_timestamp_ns,
                    "frame_count": len(segment.frames),
                    "container": "mp4",
                    "codec": segment.codec,
                    "width_px": segment.width_px,
                    "height_px": segment.height_px,
                    "clip": segment.clip,
                },
            ],
        )
        self._append_batch(
            VIDEO_FRAMES_TABLE,
            segment.frames.to_video_frames_batch(
                TABLE_SCHEMAS[VIDEO_FRAMES_TABLE],
                session_id,
                episode_id,
                camera,
                segment_id,
                first_frame_index,
            ),
        )
        self._buffered_video_bytes += len(segment.clip)
        if self._buffered_video_bytes >= self._max_buffered_video_bytes:
            self._flush_table(VIDEO_SEGMENTS_TABLE)
            self._flush_table(VIDEO_FRAMES_TABLE)

    def flush(self) -> None:
        # Sessions go last so a session row only exists once all its data is written
        tables = [table for table in TABLE_SCHEMAS if table != SESSIONS_TABLE]
        for table in [*tables, SESSIONS_TABLE]:
            self._flush_table(table)
        # Recordings without cameras or signals still get every table, so readers always find all six
        if Path(self.table_uri(SESSIONS_TABLE)).exists():
            for table in tables:
                self._create_empty_table(table)

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()

    def _append_rows(self, table: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        schema = TABLE_SCHEMAS[table]
        if table == VIDEO_SEGMENTS_TABLE:
            columns = {
                name: [row[name] for row in rows]
                for name in schema.names
                if name != "clip"
            }
            arrays = [
                lance.blob_array([row["clip"] for row in rows])
                if name == "clip"
                else pa.array(columns[name], type=schema.field(name).type)
                for name in schema.names
            ]
            batch = pa.record_batch(arrays, schema=schema)
        else:
            batch = pa.RecordBatch.from_pylist(rows, schema=schema)
        self._append_batch(table, batch)

    def _append_batch(self, table: str, batch: pa.RecordBatch) -> None:
        self._buffers[table].append(batch)
        self._buffered_rows[table] += batch.num_rows
        if (
            table != SESSIONS_TABLE
            and self._buffered_rows[table] >= self._max_buffered_rows
        ):
            self._flush_table(table)

    def _create_empty_table(self, table: str) -> None:
        uri = self.table_uri(table)
        if Path(uri).exists():
            return
        lance.write_dataset(
            TABLE_SCHEMAS[table].empty_table(),
            uri,
            schema=TABLE_SCHEMAS[table],
            mode="create",
        )

    def _flush_table(self, table: str) -> None:
        batches = self._buffers[table]
        if not batches:
            return
        uri = self.table_uri(table)
        data = pa.Table.from_batches(batches, schema=TABLE_SCHEMAS[table])
        mode = "append" if Path(uri).exists() else "create"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        lance.write_dataset(data, uri, schema=TABLE_SCHEMAS[table], mode=mode)
        logger.debug(f"Wrote {data.num_rows} rows to {uri}")
        self._buffers[table] = []
        self._buffered_rows[table] = 0
        if table == VIDEO_SEGMENTS_TABLE:
            self._buffered_video_bytes = 0


def _values_for_rust(
    values: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray | list[list[float]]:
    """Hand numeric arrays to Rust as float64 rows; lists of rows (possibly ragged) go as they are."""
    if isinstance(values, np.ndarray):
        matrix = values.reshape(len(values), -1) if values.ndim != 2 else values
        return np.ascontiguousarray(matrix, dtype=np.float64)
    return [list(row) for row in values]
