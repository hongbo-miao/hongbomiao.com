import numpy as np
from shared.constants.vehicle import REAR_AXLE_OFFSET_M
from shared.types.odometry import Odometry
from tracking.types.lane_state import LaneState
from tracking.utils.calculate_lane_distances import calculate_lane_distances

LANE_WIDTH_M = 3.5
MIN_POINT_COUNT = 8
# How far ahead to match lines, and how far a point may be from its line. Start near the car,
# because a small heading error can put far points on the wrong line
MATCHING_STAGES_M = ((12.0, 1.2), (20.0, 0.9), (30.0, 0.6))
# How much the offset, heading and curvature can change in one second beyond the prediction
PROCESS_NOISE_PER_S = np.array([0.1, 0.05, 0.03])


class LaneTracker:
    """
    An extended Kalman filter that follows the current lane.

    Dashed lines leave gaps and cars hide lines, so one image is not enough. The filter first
    predicts how the lane moves as the car drives, then corrects it with the lines it sees.
    """

    def __init__(self) -> None:
        self.state = np.zeros(3)
        self.covariance = np.diag([0.3, 0.05, 0.02]) ** 2

    @property
    def lane(self) -> LaneState:
        return LaneState(*self.state.tolist())

    def predict(self, odometry: Odometry, duration_s: float) -> None:
        """
        Move the lane backward by the distance that the car drove forward.

        A car turns around its rear axle, so turning also moves its center sideways.
        """
        distance_m = odometry.speed_mps * duration_s
        turned_rad = odometry.yaw_rate_radps * duration_s
        offset_m, heading_rad, curvature_per_m = self.state
        self.state = np.array(
            [
                offset_m
                + heading_rad * distance_m
                + curvature_per_m * distance_m**2 / 2
                - REAR_AXLE_OFFSET_M * turned_rad,
                heading_rad + curvature_per_m * distance_m - turned_rad,
                curvature_per_m,
            ],
        )
        transition = np.array(
            [
                [1.0, distance_m, distance_m**2 / 2],
                [0.0, 1.0, distance_m],
                [0.0, 0.0, 1.0],
            ],
        )
        self.covariance = transition @ self.covariance @ transition.T + np.diag(
            PROCESS_NOISE_PER_S**2 * duration_s,
        )

    def update(self, line_points: np.ndarray) -> None:
        """Correct the lane so that its lines pass through the points."""
        prior_state = self.state
        prior_information = np.linalg.inv(self.covariance)
        information = prior_information
        for range_m, max_residual_m in MATCHING_STAGES_M:
            points = line_points[line_points[:, 0] < range_m]
            distances_m = calculate_lane_distances(points, self.lane)
            # Lines are half a lane from the center, then one full lane apart
            nearest_lines_m = (
                np.floor(distances_m / LANE_WIDTH_M) + 0.5
            ) * LANE_WIDTH_M
            residuals_m = nearest_lines_m - distances_m
            is_inlier = np.abs(residuals_m) < max_residual_m
            if is_inlier.sum() < MIN_POINT_COUNT:
                continue

            points = points[is_inlier]
            jacobian = self._calculate_jacobian(points)
            # Far points are less certain, because each pixel covers more road there
            weights = 1 / (0.1 + 0.02 * points[:, 0]) ** 2
            # Neighboring points share the same errors, so count them as fewer points
            weights *= min(1.0, 20 / len(points))
            information = prior_information + (jacobian.T * weights) @ jacobian
            gradient = (jacobian.T * weights) @ residuals_m[is_inlier]
            gradient += prior_information @ (prior_state - self.state)
            self.state = self.state + np.linalg.solve(information, gradient)
        self.covariance = np.linalg.inv(information)

    def _calculate_jacobian(self, points: np.ndarray) -> np.ndarray:
        """Measure how the distances react to a small change in each part of the state."""
        step = 1e-5
        columns = []
        for index in range(len(self.state)):
            change = np.zeros(3)
            change[index] = step
            distances_after = calculate_lane_distances(
                points,
                LaneState(*(self.state + change)),
            )
            distances_before = calculate_lane_distances(
                points,
                LaneState(*(self.state - change)),
            )
            columns.append((distances_after - distances_before) / (2 * step))
        return np.stack(columns, axis=-1)
