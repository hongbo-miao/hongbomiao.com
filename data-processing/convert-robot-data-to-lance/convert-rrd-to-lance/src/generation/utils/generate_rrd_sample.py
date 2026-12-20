import io
from pathlib import Path

import numpy as np
import rerun as rr
from PIL import Image

START_NS = 1_700_000_000_000_000_000
JOINT_NAMES = ["shoulder", "elbow", "wrist"]
# Rerun fills the built-in log_time timeline with wall-clock time, so sensor time gets its own timeline
TIMELINE = "sensor_time"


def _image(index: int) -> np.ndarray:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:, :, 0] = index * 10 % 255
    image[:, index % 64, 1] = 255
    return image


def write_sample_rrd(
    path: Path,
    frame_count: int = 30,
    frame_rate_hz: int = 10,
) -> None:
    """Write a small RRD with joint positions, a 3D point, a JPEG camera and a raw RGB camera."""
    path.parent.mkdir(parents=True, exist_ok=True)
    period_ns = 1_000_000_000 // frame_rate_hz
    recording = rr.RecordingStream("robot-sample", recording_id="sample-recording")
    recording.save(path)
    recording.log("robot/joint_pos", rr.SeriesLines(names=JOINT_NAMES), static=True)
    for index in range(frame_count):
        timestamp_ns = START_NS + index * period_ns
        recording.set_time(TIMELINE, timestamp=np.datetime64(timestamp_ns, "ns"))
        recording.set_time("frame", sequence=index)
        recording.log(
            "robot/joint_pos",
            rr.Scalars([0.1 * index, 0.2 * index, 0.3 * index]),
        )
        recording.log(
            "robot/end_effector",
            rr.Points3D([[0.01 * index, 0.0, 0.5]], colors=[[255, 0, 0]]),
        )
        buffer = io.BytesIO()
        Image.fromarray(_image(index)).save(buffer, format="JPEG")
        recording.log(
            "camera/front",
            rr.EncodedImage(contents=buffer.getvalue(), media_type="image/jpeg"),
        )
        recording.log("camera/wrist", rr.Image(_image(index)))
    recording.flush()
    recording.disconnect()
