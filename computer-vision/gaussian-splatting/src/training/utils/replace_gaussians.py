import torch
from gaussian.types.gaussian_scene import GaussianScene
from torch import nn


@torch.no_grad()
def replace_gaussians(
    scene: GaussianScene,
    optimizer: torch.optim.Adam,
    kept_indices: torch.Tensor,
    added_parameters: dict[str, torch.Tensor],
) -> None:
    """Keep some Gaussians with their Adam state, and add new ones with a zero state."""
    for group in optimizer.param_groups:
        name = group["name"]
        old_parameter = group["params"][0]
        added = added_parameters[name]
        new_parameter = nn.Parameter(torch.cat([old_parameter[kept_indices], added]))

        state = optimizer.state.pop(old_parameter, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key] = torch.cat(
                    [state[key][kept_indices], torch.zeros_like(added)],
                )
        optimizer.state[new_parameter] = state
        group["params"] = [new_parameter]
        setattr(scene, name, new_parameter)
