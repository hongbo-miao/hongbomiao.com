import numpy as np
from perception.types.semantic_class import SemanticClass
from perception.utils.project_pixels_to_road import project_pixels_to_road
from simulation.types.camera_config import CameraConfig


def find_lane_line_points(
    labels: np.ndarray,
    camera_config: CameraConfig,
    max_distance_m: float = 30.0,
) -> np.ndarray:
    """Return the road positions of the lane lines, with one point per line in each image row."""
    is_line = np.pad(labels == SemanticClass.LANE_LINE, ((0, 0), (1, 1))).astype(
        np.int8,
    )
    changes = np.diff(is_line, axis=1)
    # Both lists are ordered by row and then by column, so the starts and ends match
    rows, starts = np.nonzero(changes == 1)
    _, ends = np.nonzero(changes == -1)
    centers = (starts + ends - 1) / 2

    is_below_horizon = rows >= camera_config.height_px // 2
    is_inside_image = (starts > 0) & (ends < camera_config.width_px)
    is_valid = is_below_horizon & is_inside_image
    points = project_pixels_to_road(rows[is_valid], centers[is_valid], camera_config)
    return points[points[:, 0] < max_distance_m]
