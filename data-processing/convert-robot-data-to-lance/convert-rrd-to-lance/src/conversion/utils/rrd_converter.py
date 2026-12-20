import heapq
import itertools
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from recording_lance import (
    SINGLE_EPISODE_INDEX,
    RecordingLanceWriter,
    SessionContext,
    SessionDetails,
    VideoWriter,
    convert_session,
    decode_encoded_image,
)
from rerun.chunk import RrdReader

logger = logging.getLogger(__name__)

SOURCE_FORMAT = "rrd"

# Styling and bookkeeping components that are numbers but not measurements
NON_MEASUREMENT_COMPONENT_TYPES = frozenset(
    {
        "rerun.components.AggregationPolicy",
        "rerun.components.ClassId",
        "rerun.components.Color",
        "rerun.components.DrawOrder",
        "rerun.components.FillMode",
        "rerun.components.KeypointId",
        "rerun.components.MarkerShape",
        "rerun.components.MarkerSize",
        "rerun.components.Opacity",
        "rerun.components.Radius",
        "rerun.components.SeriesVisible",
        "rerun.components.ShowLabels",
        "rerun.components.StrokeWidth",
        "rerun.components.Timestamp",
        "rerun.components.TransformRelation",
        "rerun.components.ViewCoordinates",
        "rerun.components.Visible",
    },
)
VALUE_NAME_COMPONENTS = ("SeriesLines:names", "SeriesPoints:names")
ENCODED_IMAGE_COMPONENT = "EncodedImage:blob"
RAW_IMAGE_BUFFER_COMPONENT = "Image:buffer"
RAW_IMAGE_FORMAT_COMPONENT = "Image:format"

# rerun ColorModel enum values
COLOR_MODEL_CHANNELS = {
    1: (1, None),
    2: (3, None),
    3: (4, [0, 1, 2]),
    4: (3, [2, 1, 0]),
    5: (4, [2, 1, 0]),
}
# rerun ChannelDatatype.U8
CHANNEL_DATATYPE_U8 = 6
# Rows per signal held before they are written, so memory stays bounded
MAX_BUFFERED_ROWS_PER_SIGNAL = 50_000
# Frames per camera held to put slightly out-of-order chunks back in time order before encoding.
# A frame older than every held frame and the last written one cannot be placed and is dropped.
REORDER_WINDOW_FRAMES = 30


@dataclass
class _SignalData:
    source_message_type: str | None
    widths: set[int] = field(default_factory=set)
    timestamp_ns: list[int] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)


@dataclass
class _CameraFrame:
    timestamp_ns: int
    encoded: bytes | None = None
    raw: bytes | None = None
    raw_format: dict[str, Any] | None = None


class _CameraStream:
    """Encode one camera's frames as they arrive, using a small window to fix slight disorder."""

    def __init__(self, camera: str, video: VideoWriter) -> None:
        self._camera = camera
        self._video = video
        self._pending: list[tuple[int, int, _CameraFrame]] = []
        self._order = itertools.count()
        self._last_written_ns: int | None = None
        self.dropped_frame_count = 0
        self.start_timestamp_ns: int | None = None
        self.end_timestamp_ns: int | None = None

    def add(self, frame: _CameraFrame) -> None:
        heapq.heappush(self._pending, (frame.timestamp_ns, next(self._order), frame))
        if len(self._pending) > REORDER_WINDOW_FRAMES:
            self._write(heapq.heappop(self._pending)[2])

    def close(self) -> None:
        while self._pending:
            self._write(heapq.heappop(self._pending)[2])
        self._video.close()
        if self.dropped_frame_count:
            logger.warning(
                f"Dropped {self.dropped_frame_count} frames of {self._camera} "
                f"that arrived more than {REORDER_WINDOW_FRAMES} frames out of order",
            )

    def _write(self, frame: _CameraFrame) -> None:
        if (
            self._last_written_ns is not None
            and frame.timestamp_ns < self._last_written_ns
        ):
            self.dropped_frame_count += 1
            return
        try:
            if frame.encoded is not None:
                rgb = decode_encoded_image(frame.encoded)
            elif frame.raw is not None and frame.raw_format is not None:
                rgb = _raw_image_to_rgb(frame.raw, frame.raw_format)
            else:
                return
        except (ValueError, OSError, KeyError) as error:
            logger.warning(f"Skipping a frame of {self._camera}: {error}")
            return
        self._video.add_frame(frame.timestamp_ns, rgb)
        self._last_written_ns = frame.timestamp_ns
        if self.start_timestamp_ns is None:
            self.start_timestamp_ns = frame.timestamp_ns
        self.end_timestamp_ns = frame.timestamp_ns


def _metadata(field_: pa.Field, key: str) -> str | None:
    if field_.metadata is None:
        return None
    value = field_.metadata.get(key.encode())
    return value.decode() if value is not None else None


def _index_to_ns(column: pa.Array, timeline: str) -> np.ndarray:
    if pa.types.is_timestamp(column.type) or pa.types.is_duration(column.type):
        unit = column.type.unit
        multiplier = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}[unit]
        return column.cast(pa.int64()).to_numpy(zero_copy_only=False) * multiplier
    msg = (
        f"Timeline {timeline!r} is a sequence ({column.type}), not a time. "
        "Choose a timestamp or duration timeline with --timeline."
    )
    raise ValueError(msg)


def _is_numeric_leaf(data_type: pa.DataType) -> bool:
    if pa.types.is_integer(data_type) or pa.types.is_floating(data_type):
        return True
    if (
        pa.types.is_list(data_type)
        or pa.types.is_large_list(data_type)
        or pa.types.is_fixed_size_list(data_type)
    ):
        return _is_numeric_leaf(data_type.value_type)
    return False


def _flatten_row(value: Any) -> list[float]:  # noqa: ANN401
    if isinstance(value, list):
        return [number for item in value for number in _flatten_row(item)]
    return [float(value)]


def _raw_image_to_rgb(buffer: bytes, image_format: dict[str, Any]) -> np.ndarray:
    if image_format.get("pixel_format") is not None:
        msg = f"Unsupported pixel format {image_format['pixel_format']}"
        raise ValueError(msg)
    if image_format.get("channel_datatype") not in {None, CHANNEL_DATATYPE_U8}:
        msg = f"Unsupported channel datatype {image_format['channel_datatype']}"
        raise ValueError(msg)
    channels, order = COLOR_MODEL_CHANNELS[image_format.get("color_model") or 2]
    width, height = image_format["width"], image_format["height"]
    pixels = np.frombuffer(buffer, dtype=np.uint8)[: width * height * channels].reshape(
        height,
        width,
        channels,
    )
    if channels == 1:
        return np.repeat(pixels, 3, axis=2)
    if order is not None:
        pixels = pixels[:, :, order]
    return np.ascontiguousarray(pixels)


class RrdConverter:
    def __init__(
        self,
        writer: RecordingLanceWriter,
        timeline: str = "log_time",
    ) -> None:
        self._writer = writer
        self._timeline = timeline

    def convert(
        self,
        input_path: Path,
        session_id: str | None = None,
        origin: str | None = None,
        platform_id: str | None = None,
    ) -> str | None:
        """Convert the first recording in an RRD file into one session with one episode."""
        return convert_session(
            self._writer,
            source_format=SOURCE_FORMAT,
            input_path=input_path,
            read=lambda context: self._read(input_path, context),
            session_id=session_id,
            origin=origin,
            platform_id=platform_id,
        )

    def _read(self, input_path: Path, context: SessionContext) -> SessionDetails:
        reader = RrdReader(input_path)
        recordings = reader.recordings()
        if not recordings:
            msg = f"{input_path} has no recordings"
            raise ValueError(msg)
        recording = recordings[0]

        self._context = context
        self._signals: dict[str, _SignalData] = {}
        self._value_names: dict[str, list[str]] = {}
        self._cameras: dict[str, _CameraStream] = {}
        self._start_timestamp_ns: int | None = None
        self._end_timestamp_ns: int | None = None
        chunks_without_timeline = 0

        # Chunks are streamed one at a time, and every buffer below is bounded
        for chunk in reader.stream(store=recording):
            batch = chunk.to_record_batch()
            entity = chunk.entity_path
            if chunk.is_static:
                self._read_static(entity, batch)
                continue
            if self._timeline not in batch.schema.names:
                chunks_without_timeline += 1
                continue
            timestamp_ns = _index_to_ns(batch.column(self._timeline), self._timeline)
            if ENCODED_IMAGE_COMPONENT in batch.schema.names:
                self._read_encoded_images(entity, batch, timestamp_ns)
                continue
            if RAW_IMAGE_BUFFER_COMPONENT in batch.schema.names:
                self._read_raw_images(entity, batch, timestamp_ns)
                continue
            self._read_numeric(entity, batch, timestamp_ns)

        if chunks_without_timeline:
            logger.info(
                f"Skipped {chunks_without_timeline} chunks without timeline {self._timeline!r}",
            )

        for signal, data in self._signals.items():
            self._flush_signal(signal, data)
        self._write_signal_rows()
        for camera in self._cameras.values():
            camera.close()
            self._extend_time_range(camera.start_timestamp_ns)
            self._extend_time_range(camera.end_timestamp_ns)
        context.write_episode(
            SINGLE_EPISODE_INDEX,
            start_timestamp_ns=self._start_timestamp_ns,
            end_timestamp_ns=self._end_timestamp_ns,
        )
        return SessionDetails(
            recording_id=recording.recording_id,
            start_timestamp_ns=self._start_timestamp_ns,
            end_timestamp_ns=self._end_timestamp_ns,
            metadata={
                "application_id": recording.application_id,
                "timeline": self._timeline,
                "num_recordings_in_file": len(recordings),
            },
        )

    def _extend_time_range(self, timestamp_ns: int | None) -> None:
        if timestamp_ns is None:
            return
        if self._start_timestamp_ns is None or timestamp_ns < self._start_timestamp_ns:
            self._start_timestamp_ns = timestamp_ns
        if self._end_timestamp_ns is None or timestamp_ns > self._end_timestamp_ns:
            self._end_timestamp_ns = timestamp_ns

    def _read_static(self, entity: str, batch: pa.RecordBatch) -> None:
        for component in VALUE_NAME_COMPONENTS:
            if component in batch.schema.names:
                names = batch.column(component)[0].as_py()
                if names:
                    self._value_names[entity] = [str(name) for name in names]

    def _read_numeric(
        self,
        entity: str,
        batch: pa.RecordBatch,
        timestamp_ns: np.ndarray,
    ) -> None:
        for field_ in batch.schema:
            if _metadata(field_, "rerun:kind") != "data":
                continue
            component_type = _metadata(field_, "rerun:component_type")
            if (
                component_type in NON_MEASUREMENT_COMPONENT_TYPES
                or not _is_numeric_leaf(field_.type)
            ):
                continue
            component = _metadata(field_, "rerun:component") or field_.name
            signal = f"{entity}:{component}"
            data = self._signals.setdefault(
                signal,
                _SignalData(source_message_type=component_type),
            )
            for row_timestamp_ns, row in zip(
                timestamp_ns.tolist(),
                batch.column(field_.name).to_pylist(),
                strict=True,
            ):
                if row is None:
                    continue
                values = _flatten_row(row)
                data.widths.add(len(values))
                data.timestamp_ns.append(row_timestamp_ns)
                data.values.append(values)
            if len(data.timestamp_ns) >= MAX_BUFFERED_ROWS_PER_SIGNAL:
                self._flush_signal(signal, data)

    def _camera(self, entity: str) -> _CameraStream:
        if entity not in self._cameras:
            self._cameras[entity] = _CameraStream(
                entity,
                self._context.open_video(SINGLE_EPISODE_INDEX, entity),
            )
        return self._cameras[entity]

    def _read_encoded_images(
        self,
        entity: str,
        batch: pa.RecordBatch,
        timestamp_ns: np.ndarray,
    ) -> None:
        for row_timestamp_ns, blobs in zip(
            timestamp_ns.tolist(),
            batch.column(ENCODED_IMAGE_COMPONENT).to_pylist(),
            strict=True,
        ):
            if blobs:
                self._camera(entity).add(
                    _CameraFrame(
                        timestamp_ns=row_timestamp_ns,
                        encoded=bytes(blobs[0]),
                    ),
                )

    def _read_raw_images(
        self,
        entity: str,
        batch: pa.RecordBatch,
        timestamp_ns: np.ndarray,
    ) -> None:
        if RAW_IMAGE_FORMAT_COMPONENT not in batch.schema.names:
            return
        buffers = batch.column(RAW_IMAGE_BUFFER_COMPONENT).to_pylist()
        formats = batch.column(RAW_IMAGE_FORMAT_COMPONENT).to_pylist()
        for row_timestamp_ns, buffer, image_format in zip(
            timestamp_ns.tolist(),
            buffers,
            formats,
            strict=True,
        ):
            if buffer and image_format:
                self._camera(entity).add(
                    _CameraFrame(
                        timestamp_ns=row_timestamp_ns,
                        raw=bytes(buffer[0]),
                        raw_format=image_format[0],
                    ),
                )

    def _flush_signal(self, signal: str, data: _SignalData) -> None:
        if not data.timestamp_ns:
            return
        order = np.argsort(np.asarray(data.timestamp_ns), kind="stable")
        timestamp_ns = np.asarray(data.timestamp_ns, dtype=np.int64)[order]
        self._context.write_timeseries(
            SINGLE_EPISODE_INDEX,
            signal,
            timestamp_ns,
            [data.values[index] for index in order],
        )
        self._extend_time_range(int(timestamp_ns[0]))
        self._extend_time_range(int(timestamp_ns[-1]))
        data.timestamp_ns.clear()
        data.values.clear()

    def _write_signal_rows(self) -> None:
        # Written last, since value names may come from static chunks anywhere in the file
        for signal, data in self._signals.items():
            if not data.widths:
                continue
            names = self._value_names.get(signal.split(":", 1)[0])
            self._context.write_signal(
                signal,
                data.source_message_type,
                names if names is not None and data.widths == {len(names)} else None,
            )
