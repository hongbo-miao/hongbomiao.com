import numpy as np
from simulation.types.camera_config import CameraConfig


def project_pixels_to_road(
    rows: np.ndarray,
    columns: np.ndarray,
    camera_config: CameraConfig,
) -> np.ndarray:
    """
    Find the road position behind each pixel, assuming that the road is flat.

    Pixels must be below the horizon, which is the middle row of a level camera. Returns points
    with shape (count, 2): meters forward and meters to the left of the center of the car.
    """
    pixels_below_horizon = rows + 0.5 - camera_config.height_px / 2
    pixels_right_of_center = columns + 0.5 - camera_config.width_px / 2
    distances_m = (
        camera_config.height_above_road_m
        * camera_config.focal_length_px
        / pixels_below_horizon
    )
    lefts_m = -pixels_right_of_center * distances_m / camera_config.focal_length_px
    return np.stack([distances_m + camera_config.forward_offset_m, lefts_m], axis=-1)
