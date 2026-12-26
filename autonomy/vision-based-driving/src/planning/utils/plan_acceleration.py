import math

from tracking.types.lane_state import LaneState
from tracking.types.lead_vehicle import LeadVehicle

CRUISE_SPEED_MPS = 11.0
MAX_LATERAL_ACCELERATION_MPS2 = 2.5
MAX_ACCELERATION_MPS2 = 1.5
COMFORTABLE_BRAKING_MPS2 = 2.0
MAX_BRAKING_MPS2 = 6.0
MIN_GAP_M = 4.0
TIME_GAP_S = 1.5


def plan_acceleration(
    speed_mps: float,
    lane: LaneState,
    lead_vehicle: LeadVehicle | None,
) -> float:
    """
    Decide how much to speed up or slow down, with the Intelligent Driver Model (IDM).

    The free road part speeds up to the target speed. The gap part slows down for the vehicle
    ahead, and grows quickly once the gap is shorter than the desired gap.
    """
    # Driving through a curve needs a sideways acceleration of $v^2 \kappa$
    curve_speed_mps = math.sqrt(
        MAX_LATERAL_ACCELERATION_MPS2 / max(abs(lane.curvature_per_m), 1e-6),
    )
    target_speed_mps = min(CRUISE_SPEED_MPS, curve_speed_mps)
    acceleration = 1 - (speed_mps / target_speed_mps) ** 4

    if lead_vehicle is not None:
        closing_speed_mps = speed_mps - lead_vehicle.speed_mps
        desired_gap_m = MIN_GAP_M + max(
            0.0,
            speed_mps * TIME_GAP_S
            + speed_mps
            * closing_speed_mps
            / (2 * math.sqrt(MAX_ACCELERATION_MPS2 * COMFORTABLE_BRAKING_MPS2)),
        )
        acceleration -= (desired_gap_m / lead_vehicle.gap_m) ** 2

    return max(MAX_ACCELERATION_MPS2 * acceleration, -MAX_BRAKING_MPS2)
