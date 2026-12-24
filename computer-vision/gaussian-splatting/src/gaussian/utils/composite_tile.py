import torch


def composite_tile(
    pixels: torch.Tensor,
    means: torch.Tensor,
    inverse_covariances: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    background: torch.Tensor,
) -> torch.Tensor:
    r"""
    Blend depth-sorted 2D Gaussians into pixel colors, front to back.

    $C = \sum_i c_i \alpha_i \prod_{j < i} (1 - \alpha_j)$
    """
    offsets = pixels[:, None] - means  # (pixel_count, gaussian_count, 2)
    x, y = offsets.unbind(dim=-1)
    squared_distances = (
        inverse_covariances[:, 0, 0] * x * x
        + 2 * inverse_covariances[:, 0, 1] * x * y
        + inverse_covariances[:, 1, 1] * y * y
    )
    alphas = opacities * torch.exp(-0.5 * squared_distances)
    # The share of light that passes all Gaussians up to and including each one
    transmittances = torch.cumprod(1 - alphas, dim=1)
    light_reaching = torch.cat(
        [torch.ones_like(alphas[:, :1]), transmittances[:, :-1]],
        dim=1,
    )
    weights = light_reaching * alphas
    return weights @ colors + transmittances[:, -1:] * background
