import math

import pytest
from control.utils.calculate_steering_angle import calculate_steering_angle
from shared.constants.vehicle import WHEELBASE_M
from tracking.types.lane_state import LaneState


class TestCalculateSteeringAngle:
    def test_steers_back_to_a_lane_on_the_left(self) -> None:
        assert calculate_steering_angle(LaneState(0.5, 0.0, 0.0), speed_mps=10.0) > 0

    def test_follows_a_curve_with_the_angle_of_its_radius(self) -> None:
        curvature_per_m = 1 / 40

        angle_rad = calculate_steering_angle(
            LaneState(0.0, 0.0, curvature_per_m),
            speed_mps=10.0,
        )

        assert angle_rad == pytest.approx(
            math.atan(WHEELBASE_M * curvature_per_m),
            rel=0.35,
        )
