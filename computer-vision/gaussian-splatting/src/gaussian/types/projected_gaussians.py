from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ProjectedGaussians:
    """Gaussians in front of the camera as 2D ellipses in pixels, nearest first."""

    indices: torch.Tensor  # (visible_count,), index of each one in the scene
    means: torch.Tensor  # (visible_count, 2)
    covariances: torch.Tensor  # (visible_count, 2, 2)
