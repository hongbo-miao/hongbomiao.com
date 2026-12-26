import numpy as np
from tracking.types.lane_state import LaneState


def calculate_lane_distances(points: np.ndarray, lane: LaneState) -> np.ndarray:
    """Return how far each point is to the left of the lane's center line, in meters."""
    forward = points[:, 0]
    left = points[:, 1] - lane.offset_m
    along = np.cos(lane.heading_rad) * forward + np.sin(lane.heading_rad) * left
    across = -np.sin(lane.heading_rad) * forward + np.cos(lane.heading_rad) * left
    # The distance to a circle, written so that it also works for a straight lane
    curvature = lane.curvature_per_m
    return (2 * across - curvature * (along**2 + across**2)) / (
        1 + np.hypot(curvature * along, 1 - curvature * across)
    )
