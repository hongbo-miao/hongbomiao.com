import io
import json
from pathlib import Path

import numpy as np
from mcap.writer import Writer as McapWriter
from mcap_ros2.writer import Writer as Ros2Writer
from PIL import Image

JOINT_STATE_DEFINITION = """std_msgs/Header header
string[] name
float64[] position
float64[] velocity
float64[] effort
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""

COMPRESSED_IMAGE_DEFINITION = """std_msgs/Header header
string format
uint8[] data
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""

START_NS = 1_700_000_000_000_000_000
JOINT_NAMES = ["shoulder", "elbow", "wrist"]


def _header(timestamp_ns: int) -> dict[str, object]:
    return {
        "stamp": {
            "sec": timestamp_ns // 1_000_000_000,
            "nanosec": timestamp_ns % 1_000_000_000,
        },
        "frame_id": "",
    }


def _jpeg(index: int) -> bytes:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:, :, 0] = index * 10 % 255
    image[:, index % 64, 1] = 255
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG")
    return buffer.getvalue()


def write_sample_mcap(
    path: Path,
    frame_count: int = 30,
    frame_rate_hz: int = 10,
) -> None:
    """Write a small ROS 2 MCAP with joint states, a JPEG camera and a JSON odometry topic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    period_ns = 1_000_000_000 // frame_rate_hz
    with path.open("wb") as file:
        writer = Ros2Writer(file)
        joint_state_schema = writer.register_msgdef(
            "sensor_msgs/msg/JointState",
            JOINT_STATE_DEFINITION,
        )
        image_schema = writer.register_msgdef(
            "sensor_msgs/msg/CompressedImage",
            COMPRESSED_IMAGE_DEFINITION,
        )
        mcap_writer: McapWriter = writer._writer  # noqa: SLF001
        json_schema_id = mcap_writer.register_schema(
            name="Odometry",
            encoding="jsonschema",
            data=json.dumps({"type": "object"}).encode(),
        )
        odometry_channel_id = mcap_writer.register_channel(
            topic="/odom",
            message_encoding="json",
            schema_id=json_schema_id,
        )
        mcap_writer.add_metadata("robot", {"robot_type": "lekiwi"})
        for index in range(frame_count):
            timestamp_ns = START_NS + index * period_ns
            writer.write_message(
                "/joint_states",
                joint_state_schema,
                {
                    "header": _header(timestamp_ns),
                    "name": JOINT_NAMES,
                    "position": [0.1 * index, 0.2 * index, 0.3 * index],
                    "velocity": [1.0, 2.0, 3.0],
                    "effort": [],
                },
                log_time=timestamp_ns,
                publish_time=timestamp_ns,
            )
            writer.write_message(
                "/camera/front/compressed",
                image_schema,
                {
                    "header": _header(timestamp_ns),
                    "format": "jpeg",
                    "data": _jpeg(index),
                },
                log_time=timestamp_ns,
                publish_time=timestamp_ns,
            )
            mcap_writer.add_message(
                channel_id=odometry_channel_id,
                log_time=timestamp_ns,
                publish_time=timestamp_ns,
                data=json.dumps(
                    {"pose": {"x": 0.01 * index, "y": 0.0, "theta": 0.0}},
                ).encode(),
            )
        writer.finish()
