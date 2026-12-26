import numpy as np
import pytest
from shared.types.odometry import Odometry
from tracking.lane_tracker import LaneTracker
from tracking.types.lane_state import LaneState
from tracking.utils.get_lane_point import get_lane_point


def create_line_points(lane: LaneState) -> np.ndarray:
    """Draw both lines of a lane, by moving half a lane to each side of its center."""
    points = []
    for distance_m in np.linspace(6, 25, 20):
        forward_m, left_m = get_lane_point(lane, distance_m)
        heading_rad = lane.heading_rad + lane.curvature_per_m * distance_m
        points.extend(
            (
                forward_m - side_m * np.sin(heading_rad),
                left_m + side_m * np.cos(heading_rad),
            )
            for side_m in (-1.75, 1.75)
        )
    return np.array(points)


class TestLaneTracker:
    def test_finds_a_slightly_curved_lane(self) -> None:
        lane = LaneState(offset_m=0.4, heading_rad=0.05, curvature_per_m=0.005)
        tracker = LaneTracker()

        for _ in range(20):
            tracker.predict(Odometry(speed_mps=0.0, yaw_rate_radps=0.0), duration_s=0.1)
            tracker.update(create_line_points(lane))

        assert tracker.lane.offset_m == pytest.approx(lane.offset_m, abs=0.05)
        assert tracker.lane.heading_rad == pytest.approx(lane.heading_rad, abs=0.01)
        assert tracker.lane.curvature_per_m == pytest.approx(
            lane.curvature_per_m,
            abs=0.002,
        )

    def test_uses_the_motion_of_the_car_when_no_line_is_visible(self) -> None:
        tracker = LaneTracker()

        # Turning left by 0.1 rad makes the lane point 0.1 rad to the right
        tracker.predict(Odometry(speed_mps=0.0, yaw_rate_radps=0.1), duration_s=1.0)
        tracker.update(np.empty((0, 2)))

        assert tracker.lane.heading_rad == pytest.approx(-0.1)
