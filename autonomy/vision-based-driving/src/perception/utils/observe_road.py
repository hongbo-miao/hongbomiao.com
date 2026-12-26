import numpy as np
from perception.networks.segmentation_network import SegmentationNetwork
from perception.types.camera_observation import CameraObservation
from perception.utils.find_lane_line_points import find_lane_line_points
from perception.utils.find_obstacle_points import find_obstacle_points
from perception.utils.segment_image import segment_image
from simulation.types.camera_config import CameraConfig


def observe_road(
    network: SegmentationNetwork,
    image: np.ndarray,
    camera_config: CameraConfig,
) -> CameraObservation:
    labels = segment_image(network, image)
    return CameraObservation(
        labels=labels,
        line_points=find_lane_line_points(labels, camera_config),
        obstacle_points=find_obstacle_points(labels, camera_config),
    )
