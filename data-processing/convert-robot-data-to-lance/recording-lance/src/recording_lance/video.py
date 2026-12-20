import io
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

import av
import numpy as np
from av.video.frame import PictureType
from av.video.stream import VideoStream

from recording_lance._core import SegmentFrames, pad_to_even

MICROSECONDS_PER_SECOND: Final = 1_000_000
TIME_BASE: Final = Fraction(1, MICROSECONDS_PER_SECOND)

# One fixed encoding for every source, so every clip decodes the same way and costs the same to seek.
# AV1 through SVT-AV1: the smallest files at a given quality, royalty-free, and LeRobot's default
ENCODER: Final = "libsvtav1"
CODEC: Final = "av1"
# SVT-AV1 quality, lower is better. 30 keeps fine detail at a fraction of the source size.
CRF: Final = 30
# A keyframe at least every second, by timestamp, so any frame decodes from at most 1 s of video
KEYFRAME_INTERVAL_NS: Final = 1_000_000_000
# Each clip holds up to 10 s, a few MB, so reading one frame fetches one small blob
SEGMENT_DURATION_NS: Final = 10_000_000_000
# Keyframes are forced by timestamp, so the encoder's own frame-count interval only needs to be
# longer than any real one
ENCODER_GOP_SIZE: Final = 1_000


@dataclass(frozen=True)
class EncodedSegment:
    clip: bytes
    codec: str
    width_px: int
    height_px: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    # Frame timestamps and keyframe flags, kept in Rust
    frames: SegmentFrames


def _pad_to_even(image: np.ndarray) -> np.ndarray:
    if image.shape[0] % 2 == 0 and image.shape[1] % 2 == 0:
        return image
    return pad_to_even(image)


class SegmentEncoder:
    """Encode RGB frames into one MP4 clip that starts on a keyframe."""

    def __init__(
        self,
        width_px: int,
        height_px: int,
        start_timestamp_ns: int,
    ) -> None:
        self.width_px = width_px
        self.height_px = height_px
        self.start_timestamp_ns = start_timestamp_ns
        self._buffer = io.BytesIO()
        self._container = av.open(self._buffer, mode="w", format="mp4")
        stream = self._container.add_stream(ENCODER)
        if not isinstance(stream, VideoStream):
            msg = f"Encoder {ENCODER} did not create a video stream"
            raise TypeError(msg)
        codec_context = stream.codec_context
        codec_context.width = width_px + width_px % 2
        codec_context.height = height_px + height_px % 2
        codec_context.pix_fmt = "yuv420p"
        codec_context.time_base = TIME_BASE
        codec_context.gop_size = ENCODER_GOP_SIZE
        codec_context.options = {"crf": str(CRF)}
        stream.time_base = TIME_BASE
        self._stream = stream
        self._frames = SegmentFrames(start_timestamp_ns)
        self._last_keyframe_ns: int | None = None

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def last_timestamp_ns(self) -> int:
        return self._frames.last_timestamp_ns

    def add_frame(self, timestamp_ns: int, image: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(_pad_to_even(image), format="rgb24")
        # MP4 needs strictly increasing timestamps, so duplicates are nudged forward by 1 microsecond
        frame.pts = self._frames.add(timestamp_ns)
        frame.time_base = TIME_BASE
        if (
            self._last_keyframe_ns is None
            or timestamp_ns - self._last_keyframe_ns >= KEYFRAME_INTERVAL_NS
        ):
            frame.pict_type = PictureType.I
            self._last_keyframe_ns = timestamp_ns
        self._mux(self._stream.encode(frame))

    def _mux(self, packets: list[av.Packet]) -> None:
        for packet in packets:
            if packet.is_keyframe and packet.pts is not None:
                self._frames.mark_keyframe(packet.pts)
            self._container.mux(packet)

    def finish(self) -> EncodedSegment:
        self._mux(self._stream.encode(None))
        self._container.close()
        return EncodedSegment(
            clip=self._buffer.getvalue(),
            codec=CODEC,
            width_px=self.width_px,
            height_px=self.height_px,
            start_timestamp_ns=self.start_timestamp_ns,
            end_timestamp_ns=self.last_timestamp_ns,
            frames=self._frames,
        )


class SegmentedVideoEncoder:
    """Split a stream of RGB frames into MP4 clips of up to 10 s."""

    def __init__(self) -> None:
        self._current: SegmentEncoder | None = None

    def add_frame(self, timestamp_ns: int, image: np.ndarray) -> EncodedSegment | None:
        """Add a frame. Returns the previous clip when this frame starts a new one."""
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            msg = f"Expected an RGB uint8 image of shape (height_px, width_px, 3), got {image.shape} {image.dtype}"
            raise ValueError(msg)
        height_px, width_px = image.shape[:2]
        finished: EncodedSegment | None = None
        current = self._current
        if current is not None and (
            timestamp_ns - current.start_timestamp_ns >= SEGMENT_DURATION_NS
            or (width_px, height_px) != (current.width_px, current.height_px)
        ):
            finished = current.finish()
            current = None
        if current is None:
            current = SegmentEncoder(width_px, height_px, timestamp_ns)
            self._current = current
        current.add_frame(timestamp_ns, image)
        return finished

    def finish(self) -> EncodedSegment | None:
        if self._current is None or self._current.frame_count == 0:
            return None
        segment = self._current.finish()
        self._current = None
        return segment
