import torch
from gaussian.types.gaussian_scene import GaussianScene
from training.utils.replace_gaussians import replace_gaussians

GRADIENT_THRESHOLD = 2e-4
SPLIT_SCALE_THRESHOLD = 0.05
SPLIT_SCALE_FACTOR = 1.6
MIN_OPACITY = 0.005


@torch.no_grad()
def densify_and_prune(
    scene: GaussianScene,
    optimizer: torch.optim.Adam,
    mean_gradients: torch.Tensor,
    max_gaussian_count: int,
) -> None:
    """
    Add Gaussians where the image is still wrong, and remove transparent ones.

    A large gradient on the 2D position means that the optimizer keeps pulling
    the Gaussian around, because one Gaussian cannot cover that area well.
    - Small Gaussian: clone it, to fill the empty space next to it.
    - Large Gaussian: split it into two smaller ones, to add detail.
    """
    is_visible = scene.opacities > MIN_OPACITY
    needs_detail = is_visible & (mean_gradients > GRADIENT_THRESHOLD)
    # Each clone or split adds one Gaussian, so spend the rest of the budget on the worst ones.
    remaining_count = max(max_gaussian_count - scene.gaussian_count, 0)
    budget = min(remaining_count, scene.gaussian_count)
    is_worst = torch.zeros_like(needs_detail)
    is_worst[mean_gradients.topk(budget).indices] = True
    needs_detail = needs_detail & is_worst
    is_large = scene.scales.amax(dim=1) > SPLIT_SCALE_THRESHOLD
    clone_indices = (needs_detail & ~is_large).nonzero().squeeze(dim=1)
    is_split = needs_detail & is_large
    split_indices = is_split.nonzero().squeeze(dim=1).repeat(2)
    source_indices = torch.cat([clone_indices, split_indices])

    added_parameters = {
        name: parameter[source_indices].clone()
        for name, parameter in scene.named_parameters()
    }
    # The two halves of a split start at random points drawn from the original Gaussian.
    split_slice = slice(clone_indices.numel(), None)
    local_offsets = scene.scales[split_indices] * torch.randn(
        split_indices.numel(),
        3,
        device=split_indices.device,
    )
    added_parameters["positions"][split_slice] += (
        scene.rotations[split_indices] @ local_offsets[:, :, None]
    ).squeeze(dim=-1)
    added_parameters["log_scales"][split_slice] -= torch.log(
        torch.tensor(SPLIT_SCALE_FACTOR),
    )

    kept_indices = (is_visible & ~is_split).nonzero().squeeze(dim=1)
    replace_gaussians(scene, optimizer, kept_indices, added_parameters)
