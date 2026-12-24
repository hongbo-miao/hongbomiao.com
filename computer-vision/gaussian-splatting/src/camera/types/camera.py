from dataclasses import dataclass, replace
from typing import Self

import torch


@dataclass(frozen=True)
class Camera:
    """Pinhole camera with x right, y down and z forward (the COLMAP convention)."""

    # World to camera: point_camera = rotation @ point_world + translation
    rotation: torch.Tensor  # (3, 3)
    translation: torch.Tensor  # (3,)
    focal_length: float  # In pixels
    image_size: int  # Images are square

    @property
    def position(self) -> torch.Tensor:
        return -self.rotation.T @ self.translation

    def to(self, device: torch.device) -> Self:
        return replace(
            self,
            rotation=self.rotation.to(device),
            translation=self.translation.to(device),
        )
