import math

from shared.constants.vehicle import REAR_AXLE_OFFSET_M, WHEELBASE_M
from tracking.types.lane_state import LaneState
from tracking.utils.get_lane_point import get_lane_point

MIN_LOOKAHEAD_M = 5.0
LOOKAHEAD_TIME_S = 0.7


def calculate_steering_angle(lane: LaneState, speed_mps: float) -> float:
    """
    Steer toward a point on the lane ahead, with the pure pursuit method.

    A car with a fixed steering angle drives in a circle. This finds the circle that starts at
    the rear axle and passes through the point. The angle is in radians, positive to the left.
    """
    lookahead_m = max(MIN_LOOKAHEAD_M, speed_mps * LOOKAHEAD_TIME_S)
    forward_m, left_m = get_lane_point(lane, lookahead_m)
    forward_m += REAR_AXLE_OFFSET_M
    circle_curvature = 2 * left_m / (forward_m**2 + left_m**2)
    return math.atan(WHEELBASE_M * circle_curvature)
