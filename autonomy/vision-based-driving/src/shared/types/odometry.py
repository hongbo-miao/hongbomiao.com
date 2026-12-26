from dataclasses import dataclass


@dataclass(frozen=True)
class Odometry:
    """What the car knows about its own motion, from its wheels and gyroscope."""

    speed_mps: float
    yaw_rate_radps: float
