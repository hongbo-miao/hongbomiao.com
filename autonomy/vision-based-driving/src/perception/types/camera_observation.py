from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraObservation:
    """What one camera image shows. Points are meters forward and to the left of the car."""

    labels: np.ndarray
    line_points: np.ndarray
    obstacle_points: np.ndarray
