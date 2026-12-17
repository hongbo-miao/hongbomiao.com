from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CameraView:
    """One calibrated RGB picture from capture_scene."""

    rgb: NDArray[np.uint8]
    intrinsic_k: NDArray[np.float64]
    t_world_from_optical: NDArray[np.float64]
