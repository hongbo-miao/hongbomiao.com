"""
Recording data layout in Lance.

Every converter (LeRobot v3, MCAP, RRD) writes exactly these tables with exactly these schemas,
so the tables look the same no matter which source format it came from.

Conventions
-----------
- `timestamp_ns` is int64 nanoseconds on the source clock. MCAP uses the message log time and
RRD uses the chosen timeline, both Unix epoch nanoseconds. LeRobot has no absolute clock, so
each episode starts at 0.
- `episode_id` is `{session_id}/{episode_index:06d}`.
- Video is stored as GOP-aligned MP4 clips in a Lance blob column, never as per-frame images.
"""

from typing import Final

import lance
import pyarrow as pa

SCHEMA_VERSION: Final = "1.0.0"

SESSIONS_TABLE: Final = "sessions"
EPISODES_TABLE: Final = "episodes"
SIGNALS_TABLE: Final = "signals"
TIMESERIES_TABLE: Final = "timeseries"
VIDEO_SEGMENTS_TABLE: Final = "video_segments"
VIDEO_FRAMES_TABLE: Final = "video_frames"

SOURCE_FORMATS: Final = frozenset({"lerobot_v3", "mcap", "rrd"})
ORIGINS: Final = frozenset({"simulation", "real_world"})

SESSIONS_SCHEMA: Final = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("source_format", pa.string(), nullable=False),
        pa.field("source_uri", pa.string(), nullable=False),
        # "simulation" or "real_world"
        pa.field("origin", pa.string()),
        pa.field("platform_id", pa.string()),
        pa.field("platform_type", pa.string()),
        pa.field("recording_id", pa.string()),
        pa.field("frame_rate_hz", pa.float64()),
        pa.field("start_timestamp_ns", pa.int64()),
        pa.field("end_timestamp_ns", pa.int64()),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("ingested_at", pa.timestamp("ns", tz="UTC"), nullable=False),
        # Format-specific extras that have no column of their own
        pa.field("metadata_json", pa.string()),
    ],
)

EPISODES_SCHEMA: Final = pa.schema(
    [
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("episode_index", pa.int64(), nullable=False),
        pa.field("task", pa.string()),
        pa.field("start_timestamp_ns", pa.int64()),
        pa.field("end_timestamp_ns", pa.int64()),
        pa.field("frame_count", pa.int64()),
    ],
)

SIGNALS_SCHEMA: Final = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("signal", pa.string(), nullable=False),
        # Source type, e.g. "sensor_msgs/msg/JointState", "rerun.components.Scalar", "float32"
        pa.field("source_message_type", pa.string()),
        # Names of each element of `values`, e.g. joint names
        pa.field("value_names", pa.list_(pa.string())),
    ],
)

TIMESERIES_SCHEMA: Final = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("signal", pa.string(), nullable=False),
        pa.field("timestamp_ns", pa.int64(), nullable=False),
        # Source frame number when the format has one (LeRobot), otherwise null
        pa.field("source_frame_index", pa.int64()),
        pa.field("values", pa.list_(pa.float64()), nullable=False),
    ],
)

VIDEO_SEGMENTS_SCHEMA: Final = pa.schema(
    [
        pa.field("segment_id", pa.string(), nullable=False),
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("camera", pa.string(), nullable=False),
        pa.field("segment_index", pa.int64(), nullable=False),
        pa.field("start_timestamp_ns", pa.int64(), nullable=False),
        pa.field("end_timestamp_ns", pa.int64(), nullable=False),
        pa.field("frame_count", pa.int64(), nullable=False),
        pa.field("container", pa.string(), nullable=False),
        pa.field("codec", pa.string(), nullable=False),
        pa.field("width_px", pa.int32(), nullable=False),
        pa.field("height_px", pa.int32(), nullable=False),
        lance.blob_field("clip", nullable=False),
    ],
)

VIDEO_FRAMES_SCHEMA: Final = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("camera", pa.string(), nullable=False),
        pa.field("frame_index", pa.int64(), nullable=False),
        pa.field("timestamp_ns", pa.int64(), nullable=False),
        pa.field("segment_id", pa.string(), nullable=False),
        # Position of the frame inside its clip, in decode order
        pa.field("frame_index_in_segment", pa.int64(), nullable=False),
        # Presentation timestamp inside the clip, in microseconds
        pa.field("presentation_timestamp_us", pa.int64(), nullable=False),
        pa.field("is_keyframe", pa.bool_(), nullable=False),
    ],
)

TABLE_SCHEMAS: Final[dict[str, pa.Schema]] = {
    SESSIONS_TABLE: SESSIONS_SCHEMA,
    EPISODES_TABLE: EPISODES_SCHEMA,
    SIGNALS_TABLE: SIGNALS_SCHEMA,
    TIMESERIES_TABLE: TIMESERIES_SCHEMA,
    VIDEO_SEGMENTS_TABLE: VIDEO_SEGMENTS_SCHEMA,
    VIDEO_FRAMES_TABLE: VIDEO_FRAMES_SCHEMA,
}


def make_episode_id(session_id: str, episode_index: int) -> str:
    return f"{session_id}/{episode_index:06d}"
