from perception.types.camera_observation import CameraObservation
from shared.types.odometry import Odometry
from tracking.lane_tracker import LaneTracker
from tracking.lead_vehicle_tracker import LeadVehicleTracker
from tracking.types.scene_estimate import SceneEstimate


class SceneTracker:
    """Combine all camera images so far into one estimate of the lane and the vehicle ahead."""

    def __init__(self) -> None:
        self.lane_tracker = LaneTracker()
        self.lead_vehicle_tracker = LeadVehicleTracker()

    def update(
        self,
        observation: CameraObservation,
        odometry: Odometry,
        duration_s: float,
    ) -> SceneEstimate:
        self.lane_tracker.predict(odometry, duration_s)
        self.lane_tracker.update(observation.line_points)
        lane = self.lane_tracker.lane
        self.lead_vehicle_tracker.update(observation.obstacle_points, lane, duration_s)
        return SceneEstimate(
            lane=lane,
            lead_vehicle=self.lead_vehicle_tracker.get_lead_vehicle(odometry.speed_mps),
        )
