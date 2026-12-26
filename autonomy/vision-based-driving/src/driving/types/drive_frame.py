from dataclasses import dataclass

import numpy as np
from perception.types.camera_observation import CameraObservation
from tracking.types.scene_estimate import SceneEstimate


@dataclass(frozen=True)
class DriveFrame:
    """Everything needed to draw one moment of a drive."""

    chase_image: np.ndarray
    camera_image: np.ndarray
    observation: CameraObservation
    scene: SceneEstimate
    speed_mps: float
    steering_angle_rad: float
    acceleration_mps2: float
