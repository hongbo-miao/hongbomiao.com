from dataclasses import dataclass


@dataclass(frozen=True)
class LaneState:
    """
    The center line of the current lane, seen from the car.

    It is an arc that starts beside the car. Positive values are to the left.
    """

    offset_m: float
    heading_rad: float
    curvature_per_m: float
