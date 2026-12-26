import numpy as np
import pytest
from shared.constants.vehicle import FRONT_BUMPER_OFFSET_M
from tracking.lead_vehicle_tracker import TIRE_TO_BUMPER_M, LeadVehicleTracker
from tracking.types.lane_state import LaneState

STRAIGHT_LANE = LaneState(0.0, 0.0, 0.0)


def create_obstacle_points(gap_m: float, left_m: float) -> np.ndarray:
    lefts_m = left_m + np.linspace(-0.8, 0.8, 10)
    tire_distance_m = gap_m + FRONT_BUMPER_OFFSET_M + TIRE_TO_BUMPER_M
    return np.stack([np.full(10, tire_distance_m), lefts_m], axis=-1)


class TestLeadVehicleTracker:
    def test_learns_the_speed_from_the_changing_gap(self) -> None:
        tracker = LeadVehicleTracker()

        # The gap shrinks by 0.4 m every 0.1 s, so the vehicle is 4 m/s slower
        for gap_m in np.arange(30.0, 14.0, -0.4):
            tracker.update(
                create_obstacle_points(gap_m, left_m=0.0),
                STRAIGHT_LANE,
                0.1,
            )
        lead_vehicle = tracker.get_lead_vehicle(speed_mps=10.0)

        assert lead_vehicle is not None
        assert lead_vehicle.gap_m == pytest.approx(gap_m, abs=0.3)
        assert lead_vehicle.speed_mps == pytest.approx(6.0, abs=0.3)

    def test_ignores_a_vehicle_in_the_next_lane(self) -> None:
        tracker = LeadVehicleTracker()

        tracker.update(create_obstacle_points(20.0, left_m=3.5), STRAIGHT_LANE, 0.1)

        assert tracker.get_lead_vehicle(speed_mps=10.0) is None
