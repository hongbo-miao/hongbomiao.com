import numpy as np
from numpy.typing import NDArray
from shared.constants.world import (
    HAND_JOINT_RANGES,
    MAX_REACH_M,
    MIN_BASE_DISTANCE_M,
    SHOULDER,
)


def get_unreachable_reason(
    start: NDArray[np.float64],
    target: NDArray[np.float64],
) -> str | None:
    """Why a straight line from start to target leaves the arm's reach, or None."""
    low, high = HAND_JOINT_RANGES["z"]
    # Check the target first, then points along the way.
    for fraction in np.linspace(0.0, 1.0, 21)[:0:-1]:
        point = start + fraction * (target - start)
        base_distance = float(np.linalg.norm(point[:2]))
        reach = float(np.linalg.norm(point - SHOULDER))
        if base_distance < MIN_BASE_DISTANCE_M:
            reason = f"the grasp point would be {base_distance:.2f} m from the base, too close for the arm (keep {MIN_BASE_DISTANCE_M:.2f} m or more away)"
        elif reach > MAX_REACH_M:
            reason = f"too far from the shoulder: {reach:.2f} m, and the arm reaches about {MAX_REACH_M:.2f} m pointing down"
        elif not low <= point[2] <= high:
            reason = f"z must be within {low}..{high} m"
        else:
            continue
        if fraction < 1.0:
            return "the straight line there passes out of reach: go in two moves"
        return reason
    return None
