import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv
from perception.utils.convert_semantic_image_to_labels import (
    convert_semantic_image_to_labels,
)
from simulation.types.camera_config import CameraConfig
from simulation.utils.capture_image import capture_image
from simulation.utils.create_environment import create_environment

MAX_LANE_OFFSET_M = 1.2
MAX_HEADING_OFFSET_RAD = 0.2
MIN_VEHICLE_DISTANCE_M = 7.0


def collect_images(
    camera_config: CameraConfig,
    seed: int,
    image_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Take pictures from random places on one road, together with the correct class of each pixel.

    The car is also placed off-center and at an angle. Images from perfect driving only would
    not teach the network what the road looks like when the car needs to correct itself.
    """
    random_generator = np.random.default_rng(seed)
    environment = create_environment(camera_config, seed, has_semantic_camera=True)
    images = []
    labels = []
    try:
        while len(images) < image_count:
            place_vehicle_randomly(environment, random_generator)
            environment.step([0.0, 0.0])
            images.append(capture_image(environment, "camera"))
            labels.append(
                convert_semantic_image_to_labels(
                    capture_image(environment, "semantic_camera"),
                ),
            )
    finally:
        environment.close()
    return np.stack(images), np.stack(labels)


def place_vehicle_randomly(
    environment: MetaDriveEnv,
    random_generator: np.random.Generator,
) -> None:
    vehicle = environment.agent
    road_network = environment.engine.current_map.road_network
    lanes = [lane for road in road_network.get_positive_lanes() for lane in road]
    traffic_positions = [
        traffic_vehicle.position
        for traffic_vehicle in environment.engine.traffic_manager.traffic_vehicles
    ]
    while True:
        lane = lanes[random_generator.integers(len(lanes))]
        distance_m = random_generator.uniform(0, lane.length)
        offset_m = random_generator.uniform(-MAX_LANE_OFFSET_M, MAX_LANE_OFFSET_M)
        position = lane.position(distance_m, offset_m)
        if all(
            np.linalg.norm(position - traffic_position) > MIN_VEHICLE_DISTANCE_M
            for traffic_position in traffic_positions
        ):
            break

    vehicle.set_position(position)
    vehicle.set_heading_theta(
        lane.heading_theta_at(distance_m)
        + random_generator.uniform(-MAX_HEADING_OFFSET_RAD, MAX_HEADING_OFFSET_RAD),
    )
    vehicle.set_velocity([0.0, 0.0])
