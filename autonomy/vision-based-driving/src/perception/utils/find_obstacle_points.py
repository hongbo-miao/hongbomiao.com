import numpy as np
from perception.types.semantic_class import SemanticClass
from perception.utils.project_pixels_to_road import project_pixels_to_road
from simulation.types.camera_config import CameraConfig


def find_obstacle_points(
    labels: np.ndarray,
    camera_config: CameraConfig,
) -> np.ndarray:
    """
    Return the road positions where vehicles touch the road.

    In each image column, the lowest vehicle pixel is where a vehicle meets the road, so the
    flat road assumption gives its distance.
    """
    is_vehicle = labels == SemanticClass.VEHICLE
    columns = np.flatnonzero(is_vehicle.any(axis=0))
    rows = labels.shape[0] - 1 - is_vehicle[::-1, columns].argmax(axis=0)
    is_below_horizon = rows > camera_config.height_px // 2
    return project_pixels_to_road(
        # The bottom edge of the pixel, half a pixel below its center
        rows[is_below_horizon] + 0.5,
        columns[is_below_horizon],
        camera_config,
    )
