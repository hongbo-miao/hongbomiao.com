import logging
from pathlib import Path

import imageio_ffmpeg
from driving.types.drive_frame import DriveFrame
from driving.types.perception_mode import PerceptionMode
from driving.utils.drive_road import drive_road
from evaluation.utils.draw_drive_frame import CHASE_CAMERA_SIZE, draw_drive_frame
from simulation.types.camera_config import CameraConfig
from simulation.utils.create_environment import STEP_DURATION_S

logger = logging.getLogger(__name__)

VIDEO_SIZE = (1200, 600)


def record_drive(
    seed: int,
    camera_config: CameraConfig,
    network_path: Path,
    video_path: Path,
) -> None:
    """Drive one road with the camera and save a video of what the car sees and decides."""
    writer = imageio_ffmpeg.write_frames(
        str(video_path),
        VIDEO_SIZE,
        fps=1 / STEP_DURATION_S,
        macro_block_size=8,
    )
    writer.send(None)

    def write_frame(frame: DriveFrame) -> None:
        writer.send(draw_drive_frame(frame).tobytes())

    try:
        result = drive_road(
            seed,
            PerceptionMode.CAMERA,
            camera_config,
            network_path,
            on_frame=write_frame,
            chase_camera_size=CHASE_CAMERA_SIZE,
        )
    finally:
        writer.close()
    logger.info(f"Saved {video_path}: {result.outcome} after {result.distance_m:.0f} m")
