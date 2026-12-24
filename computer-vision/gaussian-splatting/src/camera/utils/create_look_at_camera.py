import math

import torch
from camera.types.camera import Camera


def create_look_at_camera(
    position: torch.Tensor,
    target: torch.Tensor,
    image_size: int,
    field_of_view_degree: float = 45.0,
) -> Camera:
    world_down = torch.tensor([0.0, 1.0, 0.0], device=position.device)
    forward = torch.nn.functional.normalize(target - position, dim=0)
    right = torch.nn.functional.normalize(
        torch.linalg.cross(world_down, forward),
        dim=0,
    )
    down = torch.linalg.cross(forward, right)
    rotation = torch.stack([right, down, forward])
    return Camera(
        rotation=rotation,
        translation=-rotation @ position,
        focal_length=image_size
        / (2 * math.tan(math.radians(field_of_view_degree) / 2)),
        image_size=image_size,
    )
