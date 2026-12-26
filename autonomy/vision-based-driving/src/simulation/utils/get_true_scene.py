import math

import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.utils.math import wrap_to_pi
from tracking.types.lane_state import LaneState
from tracking.types.lead_vehicle import LeadVehicle
from tracking.types.scene_estimate import SceneEstimate
from tracking.utils.calculate_lane_distances import calculate_lane_distances

PREVIEW_DISTANCE_M = 8.0
LANE_HALF_WIDTH_M = 1.2
MAX_LEAD_DISTANCE_M = 50.0


def get_true_scene(environment: MetaDriveEnv, lane_index: int) -> SceneEstimate:
    """Read the exact lane and the vehicle ahead from the simulator."""
    vehicle = environment.agent
    navigation = vehicle.navigation
    lane = navigation.current_ref_lanes[lane_index]
    distance_m, _ = lane.local_coordinates(vehicle.position)
    center = vehicle.convert_to_local_coordinates(
        lane.position(distance_m, 0),
        vehicle.position,
    )
    lane_heading_rad = lane.heading_theta_at(distance_m)

    preview_distance_m = distance_m + PREVIEW_DISTANCE_M
    preview_lane = lane
    if preview_distance_m > lane.length and navigation.next_ref_lanes is not None:
        preview_distance_m -= lane.length
        preview_lane = navigation.next_ref_lanes[lane_index]
    preview_heading_rad = preview_lane.heading_theta_at(preview_distance_m)

    lane_state = LaneState(
        offset_m=float(center[1]),
        heading_rad=float(wrap_to_pi(lane_heading_rad - vehicle.heading_theta)),
        curvature_per_m=float(
            wrap_to_pi(preview_heading_rad - lane_heading_rad) / PREVIEW_DISTANCE_M,
        ),
    )
    return SceneEstimate(
        lane=lane_state,
        lead_vehicle=find_true_lead_vehicle(environment, lane_state),
    )


def find_true_lead_vehicle(
    environment: MetaDriveEnv,
    lane: LaneState,
) -> LeadVehicle | None:
    vehicle = environment.agent
    lead_vehicle = None
    for other_vehicle in environment.engine.traffic_manager.traffic_vehicles:
        point = vehicle.convert_to_local_coordinates(
            other_vehicle.position,
            vehicle.position,
        )
        is_ahead = 0 < point[0] < MAX_LEAD_DISTANCE_M
        if (
            not is_ahead
            or abs(calculate_lane_distances(point[None], lane)[0]) > LANE_HALF_WIDTH_M
        ):
            continue
        gap_m = math.hypot(*point) - (vehicle.LENGTH + other_vehicle.LENGTH) / 2
        if lead_vehicle is None or gap_m < lead_vehicle.gap_m:
            lead_vehicle = LeadVehicle(
                gap_m=max(gap_m, 0.1),
                speed_mps=float(np.dot(other_vehicle.velocity, vehicle.heading)),
            )
    return lead_vehicle
