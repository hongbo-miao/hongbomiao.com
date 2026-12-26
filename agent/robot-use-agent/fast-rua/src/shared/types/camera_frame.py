from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from shared.types.camera import Camera


@dataclass
class CameraFrame:
    rgb: NDArray[np.uint8]
    depth: NDArray[np.float32]  # metres along the optical axis
    robot_mask: NDArray[np.bool_]  # pixels showing the robot itself
    camera: Camera
