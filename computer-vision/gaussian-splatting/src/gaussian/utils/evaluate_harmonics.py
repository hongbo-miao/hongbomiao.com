import torch

HARMONICS_CONSTANT_0 = 0.28209479177387814  # $\frac{1}{2\sqrt{\pi}}$
HARMONICS_CONSTANT_1 = 0.4886025119029199  # $\frac{\sqrt{3}}{2\sqrt{\pi}}$


def evaluate_harmonics(
    harmonics: torch.Tensor,
    directions: torch.Tensor,
) -> torch.Tensor:
    """Get each Gaussian's color as seen from a direction, with degree 1 harmonics."""
    x, y, z = directions.unbind(dim=-1)
    basis = torch.stack(
        [
            torch.full_like(x, HARMONICS_CONSTANT_0),
            -HARMONICS_CONSTANT_1 * y,
            HARMONICS_CONSTANT_1 * z,
            -HARMONICS_CONSTANT_1 * x,
        ],
        dim=-1,
    )
    return (0.5 + (basis[:, :, None] * harmonics).sum(dim=1)).clamp(min=0)
