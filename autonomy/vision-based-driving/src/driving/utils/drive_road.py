import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
from control.utils.calculate_steering_angle import calculate_steering_angle
from control.utils.convert_acceleration_to_pedals import (
    convert_acceleration_to_pedals,
)
from driving.types.drive_frame import DriveFrame
from driving.types.drive_result import DriveOutcome, DriveResult
from driving.types.perception_mode import PerceptionMode
from perception.utils.load_segmentation_network import load_segmentation_network
from perception.utils.observe_road import observe_road
from planning.utils.plan_acceleration import plan_acceleration
from simulation.types.camera_config import CameraConfig
from simulation.utils.capture_image import capture_image
from simulation.utils.create_environment import STEP_DURATION_S, create_environment
from simulation.utils.get_odometry import get_odometry
from simulation.utils.get_true_scene import get_true_scene
from tracking.scene_tracker import SceneTracker
from tracking.types.lane_state import LaneState
from tracking.types.scene_estimate import SceneEstimate

HALF_LANE_WIDTH_M = 1.75


def drive_road(
    seed: int,
    perception_mode: PerceptionMode,
    camera_config: CameraConfig,
    network_path: Path,
    on_frame: Callable[[DriveFrame], None] | None = None,
    chase_camera_size: tuple[int, int] | None = None,
) -> DriveResult:
    """Drive one road from start to end: look, track, plan, then steer and press the pedals."""
    uses_camera = perception_mode == PerceptionMode.CAMERA
    network = load_segmentation_network(network_path) if uses_camera else None
    environment = create_environment(
        camera_config,
        seed,
        has_camera=uses_camera,
        chase_camera_size=chase_camera_size,
    )
    try:
        vehicle = environment.agent
        max_steering_rad = math.radians(vehicle.max_steering)
        lane_index = vehicle.lane.index[2]
        tracker = SceneTracker()
        previous_heading_rad = vehicle.heading_theta
        lane_offsets_m = []
        perception_errors_m = []
        outcome = None
        # The first image is taken after one step, once the car stands on the road
        environment.step([0.0, 0.0])

        while outcome is None:
            odometry = get_odometry(environment, previous_heading_rad, STEP_DURATION_S)
            previous_heading_rad = vehicle.heading_theta
            true_scene = get_true_scene(environment, lane_index)

            if network is not None:
                image = capture_image(environment, "camera")
                observation = observe_road(network, image, camera_config)
                scene = tracker.update(observation, odometry, STEP_DURATION_S)
            elif perception_mode == PerceptionMode.PERFECT:
                scene = true_scene
            else:
                scene = SceneEstimate(lane=LaneState(0.0, 0.0, 0.0), lead_vehicle=None)

            acceleration_mps2 = plan_acceleration(
                odometry.speed_mps,
                scene.lane,
                scene.lead_vehicle,
            )
            steering_angle_rad = calculate_steering_angle(
                scene.lane,
                odometry.speed_mps,
            )

            if on_frame is not None and network is not None:
                on_frame(
                    DriveFrame(
                        chase_image=capture_image(environment, "chase_camera"),
                        camera_image=image,
                        observation=observation,
                        scene=scene,
                        speed_mps=odometry.speed_mps,
                        steering_angle_rad=steering_angle_rad,
                        acceleration_mps2=acceleration_mps2,
                    ),
                )

            lane_offsets_m.append(abs(true_scene.lane.offset_m))
            perception_errors_m.append(
                abs(scene.lane.offset_m - true_scene.lane.offset_m),
            )
            _, _, _, is_truncated, information = environment.step(
                [
                    float(np.clip(steering_angle_rad / max_steering_rad, -1, 1)),
                    convert_acceleration_to_pedals(acceleration_mps2),
                ],
            )
            if information["crash"]:
                outcome = DriveOutcome.CRASHED
            elif information["out_of_road"] or lane_offsets_m[-1] > HALF_LANE_WIDTH_M:
                outcome = DriveOutcome.LEFT_LANE
            elif information["arrive_dest"]:
                outcome = DriveOutcome.ARRIVED
            elif is_truncated:
                outcome = DriveOutcome.TIMED_OUT

        return DriveResult(
            outcome=outcome,
            distance_m=float(vehicle.navigation.travelled_length),
            duration_s=len(lane_offsets_m) * STEP_DURATION_S,
            mean_lane_offset_m=float(np.mean(lane_offsets_m)),
            max_lane_offset_m=float(np.max(lane_offsets_m)),
            mean_perception_error_m=float(np.mean(perception_errors_m)),
        )
    finally:
        environment.close()
