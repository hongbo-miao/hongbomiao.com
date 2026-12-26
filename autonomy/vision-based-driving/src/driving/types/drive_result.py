from dataclasses import dataclass
from enum import StrEnum


class DriveOutcome(StrEnum):
    ARRIVED = "arrived"
    CRASHED = "crashed"
    LEFT_LANE = "left lane"
    TIMED_OUT = "timed out"


@dataclass(frozen=True)
class DriveResult:
    outcome: DriveOutcome
    distance_m: float
    duration_s: float
    mean_lane_offset_m: float
    max_lane_offset_m: float
    # How wrong the camera was about the position in the lane. Zero for perfect perception
    mean_perception_error_m: float
