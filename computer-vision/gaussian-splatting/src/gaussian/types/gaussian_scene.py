import torch
from torch import nn


class GaussianScene(nn.Module):
    """
    A scene stored as a set of 3D Gaussians.

    Each raw parameter is unbounded, so the optimizer can move it freely. The
    properties below map it to a valid value.
    """

    def __init__(
        self,
        positions: torch.Tensor,
        log_scales: torch.Tensor,
        quaternions: torch.Tensor,
        opacity_logits: torch.Tensor,
        harmonics: torch.Tensor,
    ) -> None:
        super().__init__()
        self.positions = nn.Parameter(positions)  # (gaussian_count, 3)
        self.log_scales = nn.Parameter(log_scales)  # (gaussian_count, 3)
        self.quaternions = nn.Parameter(quaternions)  # (gaussian_count, 4), w first
        self.opacity_logits = nn.Parameter(opacity_logits)  # (gaussian_count,)
        self.harmonics = nn.Parameter(harmonics)  # (gaussian_count, 4, 3)

    @property
    def gaussian_count(self) -> int:
        return self.positions.shape[0]

    @property
    def scales(self) -> torch.Tensor:
        return self.log_scales.exp()

    @property
    def opacities(self) -> torch.Tensor:
        return self.opacity_logits.sigmoid()

    @property
    def rotations(self) -> torch.Tensor:
        w, x, y, z = nn.functional.normalize(self.quaternions, dim=-1).unbind(dim=-1)
        return torch.stack(
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y),
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x),
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y),
            ],
            dim=-1,
        ).reshape(-1, 3, 3)

    @property
    def covariances(self) -> torch.Tensor:
        # $\Sigma = R S S^T R^T$
        rotation_scale = self.rotations * self.scales[:, None, :]
        return rotation_scale @ rotation_scale.transpose(1, 2)
