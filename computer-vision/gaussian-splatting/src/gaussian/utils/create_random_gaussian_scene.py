import torch
from gaussian.types.gaussian_scene import GaussianScene

INITIAL_OPACITY = 0.1
NEIGHBOR_COUNT = 3


def create_random_gaussian_scene(
    gaussian_count: int,
    device: torch.device,
) -> GaussianScene:
    """Start from gray round Gaussians at random positions in a box around the scene."""
    box_min = torch.tensor([-1.5, -1.2, -1.5])
    box_max = torch.tensor([1.5, 0.1, 1.5])
    positions = box_min + torch.rand(gaussian_count, 3) * (box_max - box_min)

    # Each Gaussian starts about as wide as the gap to its nearest neighbors.
    distances = torch.cdist(positions, positions).fill_diagonal_(torch.inf)
    neighbor_distances = distances.topk(NEIGHBOR_COUNT, largest=False).values
    log_scales = neighbor_distances.mean(dim=1).log()[:, None].repeat(1, 3)

    quaternions = torch.zeros(gaussian_count, 4)
    quaternions[:, 0] = 1
    return GaussianScene(
        positions=positions,
        log_scales=log_scales,
        quaternions=quaternions,
        opacity_logits=torch.logit(torch.full((gaussian_count,), INITIAL_OPACITY)),
        harmonics=torch.zeros(gaussian_count, 4, 3),
    ).to(device)
