import math

from tracking.types.lane_state import LaneState


def get_lane_point(lane: LaneState, distance_m: float) -> tuple[float, float]:
    """Return the point on the center line after driving a distance along it."""
    # A tiny curvature stands in for a straight lane, to avoid dividing by zero
    curvature = lane.curvature_per_m if abs(lane.curvature_per_m) > 1e-6 else 1e-6
    end_heading = lane.heading_rad + curvature * distance_m
    forward_m = (math.sin(end_heading) - math.sin(lane.heading_rad)) / curvature
    left_m = (math.cos(lane.heading_rad) - math.cos(end_heading)) / curvature
    return forward_m, lane.offset_m + left_m
