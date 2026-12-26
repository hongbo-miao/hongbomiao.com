import pytest
from planning.utils.plan_acceleration import CRUISE_SPEED_MPS, plan_acceleration
from tracking.types.lane_state import LaneState
from tracking.types.lead_vehicle import LeadVehicle

STRAIGHT_LANE = LaneState(0.0, 0.0, 0.0)


class TestPlanAcceleration:
    def test_holds_the_cruise_speed_on_an_empty_road(self) -> None:
        assert plan_acceleration(
            CRUISE_SPEED_MPS,
            STRAIGHT_LANE,
            None,
        ) == pytest.approx(0)

    def test_brakes_for_a_sharp_curve(self) -> None:
        sharp_lane = LaneState(0.0, 0.0, 1 / 20)

        assert plan_acceleration(CRUISE_SPEED_MPS, sharp_lane, None) < 0

    def test_brakes_for_a_stopped_vehicle(self) -> None:
        stopped_vehicle = LeadVehicle(gap_m=15.0, speed_mps=0.0)

        assert plan_acceleration(CRUISE_SPEED_MPS, STRAIGHT_LANE, stopped_vehicle) < -2
