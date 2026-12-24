import torch


def invert_2x2(matrices: torch.Tensor) -> torch.Tensor:
    a, b, c, d = matrices.flatten(start_dim=1).unbind(dim=-1)
    determinants = a * d - b * c
    adjugates = torch.stack([d, -b, -c, a], dim=-1).reshape(-1, 2, 2)
    return adjugates / determinants[:, None, None]
