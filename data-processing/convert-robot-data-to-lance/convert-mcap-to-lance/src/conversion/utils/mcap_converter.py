import json
import logging
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
import numpy as np
from conversion.utils.message_flattening import (
    ImageMessage,
    find_image,
    flatten_numeric,
    to_plain,
)
from mcap.reader import make_reader
from mcap.records import Channel, Schema
from mcap_protobuf.decoder import DecoderFactory as ProtobufDecoderFactory
from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory
from recording_lance import (
    SINGLE_EPISODE_INDEX,
    RecordingLanceWriter,
    SessionContext,
    SessionDetails,
    VideoWriter,
    convert_session,
    decode_encoded_image,
    raw_image_to_rgb,
)

logger = logging.getLogger(__name__)

SOURCE_FORMAT = "mcap"
MAX_BUFFERED_ROWS_PER_SIGNAL = 50_000

Decoder = Callable[[bytes], Any]


def _align_to_names(
    signal: str,
    row: list[float],
    names: list[str] | None,
    first_names: list[str] | None,
) -> list[float] | None:
    """Put values in the order of the signal's first names, as JointState may reorder its joints."""
    if names is None or first_names is None or names == first_names:
        return row
    if sorted(names) != sorted(first_names):
        logger.warning(
            f"Skipping a {signal} row whose names {names} differ from {first_names}",
        )
        return None
    position = {name: index for index, name in enumerate(names)}
    return [row[position[name]] for name in first_names]


@dataclass
class _SignalBuffer:
    timestamp_ns: list[int] = field(default_factory=list)
    values: list[list[float]] = field(default_factory=list)


class _CompressedVideoDecoder:
    """Decode a topic of H.264/H.265/AV1/VP9 samples, keeping each frame's message timestamp."""

    def __init__(self, codec: str) -> None:
        self._context = av.CodecContext.create(
            "hevc" if codec == "h265" else codec,
            "r",
        )
        self._pending_timestamp_ns: deque[int] = deque()

    def decode(self, timestamp_ns: int, data: bytes) -> list[tuple[int, np.ndarray]]:
        self._pending_timestamp_ns.append(timestamp_ns)
        return self._frames(self._context.decode(av.Packet(data)))

    def flush(self) -> list[tuple[int, np.ndarray]]:
        return self._frames(self._context.decode(None))

    def _frames(self, frames: list[Any]) -> list[tuple[int, np.ndarray]]:
        decoded = []
        for frame in frames:
            timestamp_ns = (
                self._pending_timestamp_ns.popleft()
                if self._pending_timestamp_ns
                else 0
            )
            decoded.append((timestamp_ns, frame.to_ndarray(format="rgb24")))
        return decoded


class _ChannelDecoders:
    def __init__(self) -> None:
        self._factories = [Ros2DecoderFactory(), ProtobufDecoderFactory()]
        self._decoders: dict[int, Decoder | None] = {}

    def get(self, channel: Channel, schema: Schema | None) -> Decoder | None:
        if channel.id not in self._decoders:
            self._decoders[channel.id] = self._create(channel, schema)
        return self._decoders[channel.id]

    def _create(self, channel: Channel, schema: Schema | None) -> Decoder | None:
        if channel.message_encoding == "json":
            return json.loads
        for factory in self._factories:
            decoder = factory.decoder_for(channel.message_encoding, schema)
            if decoder is not None:
                return decoder
        logger.warning(
            f"Skipping topic {channel.topic}: no decoder for message encoding {channel.message_encoding!r}",
        )
        return None


def _image_to_rgb(image: ImageMessage) -> np.ndarray | None:
    try:
        if image.kind == "raw" and image.width is not None and image.height is not None:
            return raw_image_to_rgb(
                image.data,
                image.width,
                image.height,
                image.format,
                image.step,
            )
        return decode_encoded_image(image.data)
    except (ValueError, OSError) as error:
        logger.warning(f"Skipping image in format {image.format!r}: {error}")
        return None


class _MessageCollector:
    """Turn one MCAP file's messages into signals and camera videos of a single episode."""

    def __init__(self, context: SessionContext) -> None:
        self._context = context
        self._signal_buffers: dict[str, _SignalBuffer] = defaultdict(_SignalBuffer)
        self._signals: set[str] = set()
        self._value_names: dict[str, list[str] | None] = {}
        self._video_writers: dict[str, VideoWriter] = {}
        self._video_decoders: dict[str, _CompressedVideoDecoder] = {}
        self.message_counts: dict[str, int] = defaultdict(int)
        self.start_timestamp_ns: int | None = None
        self.end_timestamp_ns: int | None = None

    def add_message(
        self,
        channel: Channel,
        schema: Schema | None,
        timestamp_ns: int,
        message: dict[str, Any],
    ) -> None:
        self.start_timestamp_ns = (
            timestamp_ns
            if self.start_timestamp_ns is None
            else min(self.start_timestamp_ns, timestamp_ns)
        )
        self.end_timestamp_ns = (
            timestamp_ns
            if self.end_timestamp_ns is None
            else max(self.end_timestamp_ns, timestamp_ns)
        )
        self.message_counts[channel.topic] += 1
        image = find_image(message)
        if image is not None:
            self._add_image(channel.topic, timestamp_ns, image)
            return
        source_message_type = (
            schema.name if schema is not None else channel.message_encoding
        )
        values, value_names = flatten_numeric(message)
        for path, row in values.items():
            signal = f"{channel.topic}/{path}"
            if signal not in self._signals:
                self._signals.add(signal)
                self._value_names[signal] = value_names.get(path)
                self._context.write_signal(
                    signal,
                    source_message_type,
                    value_names.get(path),
                )
            row = _align_to_names(  # noqa: PLW2901
                signal,
                row,
                value_names.get(path),
                self._value_names[signal],
            )
            if row is None:
                continue
            buffer = self._signal_buffers[signal]
            buffer.timestamp_ns.append(timestamp_ns)
            buffer.values.append(row)
            if len(buffer.timestamp_ns) >= MAX_BUFFERED_ROWS_PER_SIGNAL:
                self._flush_signal(signal, buffer)

    def _add_image(self, topic: str, timestamp_ns: int, image: ImageMessage) -> None:
        if topic not in self._video_writers:
            self._video_writers[topic] = self._context.open_video(
                SINGLE_EPISODE_INDEX,
                topic,
            )
        if image.kind == "video":
            if topic not in self._video_decoders:
                self._video_decoders[topic] = _CompressedVideoDecoder(image.format)
            frames = self._video_decoders[topic].decode(timestamp_ns, image.data)
        else:
            rgb = _image_to_rgb(image)
            frames = [] if rgb is None else [(timestamp_ns, rgb)]
        for frame_timestamp_ns, frame in frames:
            self._video_writers[topic].add_frame(frame_timestamp_ns, frame)

    def finish(self) -> None:
        for topic, video_decoder in self._video_decoders.items():
            for frame_timestamp_ns, frame in video_decoder.flush():
                self._video_writers[topic].add_frame(frame_timestamp_ns, frame)
        for video_writer in self._video_writers.values():
            video_writer.close()
        for signal, buffer in self._signal_buffers.items():
            self._flush_signal(signal, buffer)
        self._context.write_episode(
            SINGLE_EPISODE_INDEX,
            start_timestamp_ns=self.start_timestamp_ns,
            end_timestamp_ns=self.end_timestamp_ns,
        )

    def _flush_signal(self, signal: str, buffer: _SignalBuffer) -> None:
        if not buffer.timestamp_ns:
            return
        self._context.write_timeseries(
            SINGLE_EPISODE_INDEX,
            signal,
            buffer.timestamp_ns,
            buffer.values,
        )
        buffer.timestamp_ns.clear()
        buffer.values.clear()


class McapConverter:
    def __init__(
        self,
        writer: RecordingLanceWriter,
        timestamp_field: str = "log_time",
    ) -> None:
        if timestamp_field not in {"log_time", "publish_time"}:
            msg = f"timestamp_field must be log_time or publish_time, got {timestamp_field!r}"
            raise ValueError(msg)
        self._writer = writer
        self._timestamp_field = timestamp_field

    def convert(
        self,
        input_path: Path,
        session_id: str | None = None,
        origin: str | None = None,
        platform_id: str | None = None,
    ) -> str | None:
        """Convert one MCAP file into one session with one episode. Returns the session ID, or None if skipped."""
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
        collector = _MessageCollector(context)
        decoders = _ChannelDecoders()
        with input_path.open("rb") as file:
            reader = make_reader(file)
            header = reader.get_header()
            metadata = {
                record.name: record.metadata for record in reader.iter_metadata()
            }
            for schema, channel, message in reader.iter_messages(log_time_order=True):
                decoder = decoders.get(channel, schema)
                if decoder is None:
                    continue
                plain = to_plain(decoder(message.data))
                if isinstance(plain, dict):
                    collector.add_message(
                        channel,
                        schema,
                        getattr(message, self._timestamp_field),
                        plain,
                    )
        collector.finish()
        return SessionDetails(
            start_timestamp_ns=collector.start_timestamp_ns,
            end_timestamp_ns=collector.end_timestamp_ns,
            metadata={
                "mcap_profile": header.profile,
                "mcap_library": header.library,
                "mcap_metadata": metadata,
                "timestamp_field": self._timestamp_field,
                "message_counts": dict(collector.message_counts),
            },
        )
