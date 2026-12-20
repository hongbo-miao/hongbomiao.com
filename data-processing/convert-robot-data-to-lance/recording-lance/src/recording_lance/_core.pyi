import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

def decode_encoded_image(data: bytes) -> NDArray[np.uint8]: ...
def raw_image_to_rgb(
    data: bytes,
    width_px: int,
    height_px: int,
    encoding: str,
    row_stride_bytes: int | None = None,
) -> NDArray[np.uint8]: ...
def pad_to_even(image: NDArray[np.uint8]) -> NDArray[np.uint8]: ...
def build_timeseries_batch(
    schema: pa.Schema,
    session_id: str,
    episode_id: str,
    signal: str,
    timestamp_ns: NDArray[np.int64],
    values: NDArray[np.float64] | list[list[float]],
    source_frame_index: NDArray[np.int64] | None = None,
) -> pa.RecordBatch: ...

class SegmentFrames:
    def __init__(self, start_timestamp_ns: int) -> None: ...
    def add(self, timestamp_ns: int) -> int: ...
    def mark_keyframe(self, presentation_timestamp_us: int) -> None: ...
    @property
    def last_timestamp_ns(self) -> int: ...
    @property
    def timestamp_ns(self) -> list[int]: ...
    @property
    def presentation_timestamp_us(self) -> list[int]: ...
    @property
    def is_keyframe(self) -> list[bool]: ...
    def __len__(self) -> int: ...
    def to_video_frames_batch(
        self,
        schema: pa.Schema,
        session_id: str,
        episode_id: str,
        camera: str,
        segment_id: str,
        first_frame_index: int,
    ) -> pa.RecordBatch: ...
