import numpy as np
from shared.constants.vehicle import FRONT_BUMPER_OFFSET_M
from tracking.types.lane_state import LaneState
from tracking.types.lead_vehicle import LeadVehicle
from tracking.utils.calculate_lane_distances import calculate_lane_distances

LANE_HALF_WIDTH_M = 1.2
MIN_POINT_COUNT = 3
TIRE_TO_BUMPER_M = 0.8
MAX_GAP_JUMP_M = 8.0
MAX_MISSED_DURATION_S = 1.0
ACCELERATION_NOISE_MPS2 = 3.0


class LeadVehicleTracker:
    """
    A Kalman filter for the gap to the vehicle ahead and how fast the gap changes.

    One image only shows the distance. Watching it over time also gives the speed.
    """

    def __init__(self) -> None:
        self.state: np.ndarray | None = None
        self.covariance = np.zeros((2, 2))
        self.missed_duration_s = 0.0

    def get_lead_vehicle(self, speed_mps: float) -> LeadVehicle | None:
        if self.state is None:
            return None
        gap_m, gap_rate_mps = self.state.tolist()
        return LeadVehicle(
            gap_m=max(gap_m, 0.1),
            speed_mps=max(speed_mps + gap_rate_mps, 0.0),
        )

    def update(
        self,
        obstacle_points: np.ndarray,
        lane: LaneState,
        duration_s: float,
    ) -> None:
        self._predict(duration_s)
        gap_m = self._measure_gap(obstacle_points, lane)
        if gap_m is None:
            self.missed_duration_s += duration_s
            if self.missed_duration_s > MAX_MISSED_DURATION_S:
                self.state = None
            return

        self.missed_duration_s = 0.0
        if self.state is None or abs(gap_m - self.state[0]) > MAX_GAP_JUMP_M:
            # A new vehicle. Its speed is unknown, so start with the same speed as the car
            self.state = np.array([gap_m, 0.0])
            self.covariance = np.diag([2.0, 5.0]) ** 2
            return

        # One pixel covers more road when it is farther away
        measurement_variance = (0.3 + 0.002 * gap_m**2) ** 2
        gain = self.covariance[:, 0] / (self.covariance[0, 0] + measurement_variance)
        self.state = self.state + gain * (gap_m - self.state[0])
        self.covariance = self.covariance - np.outer(gain, self.covariance[0])

    def _predict(self, duration_s: float) -> None:
        if self.state is None:
            return
        transition = np.array([[1.0, duration_s], [0.0, 1.0]])
        noise_direction = np.array([duration_s**2 / 2, duration_s])
        self.state = transition @ self.state
        self.covariance = (
            transition @ self.covariance @ transition.T
            + np.outer(noise_direction, noise_direction) * ACCELERATION_NOISE_MPS2**2
        )

    @staticmethod
    def _measure_gap(obstacle_points: np.ndarray, lane: LaneState) -> float | None:
        lane_distances_m = calculate_lane_distances(obstacle_points, lane)
        distances_m = obstacle_points[np.abs(lane_distances_m) < LANE_HALF_WIDTH_M, 0]
        if len(distances_m) < MIN_POINT_COUNT:
            return None
        # Only the tires touch the road, so use the closest points. The bumper is behind the tires
        tire_distance_m = float(np.quantile(distances_m, 0.1))
        return tire_distance_m - TIRE_TO_BUMPER_M - FRONT_BUMPER_OFFSET_M
