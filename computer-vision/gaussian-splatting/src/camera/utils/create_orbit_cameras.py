import math

import torch
from camera.types.camera import Camera
from camera.utils.create_look_at_camera import create_look_at_camera

GOLDEN_ANGLE = math.pi * (3 - math.sqrt(5))


def create_orbit_cameras(
    camera_count: int,
    image_size: int,
    min_elevation_degree: float,
    max_elevation_degree: float,
    angle_step: float = GOLDEN_ANGLE,
    distance: float = 4.0,
) -> list[Camera]:
    """Place cameras around the scene, rising from the minimum to the maximum elevation."""
    target = torch.tensor([0.0, -0.3, 0.0])
    cameras = []
    for camera_index in range(camera_count):
        progress = (camera_index + 0.5) / camera_count
        elevation = math.radians(
            min_elevation_degree
            + progress * (max_elevation_degree - min_elevation_degree),
        )
        azimuth = camera_index * angle_step
        direction = torch.tensor(
            [
                math.cos(elevation) * math.cos(azimuth),
                -math.sin(elevation),
                math.cos(elevation) * math.sin(azimuth),
            ],
        )
        cameras.append(
            create_look_at_camera(
                position=target + distance * direction,
                target=target,
                image_size=image_size,
            ),
        )
    return cameras
