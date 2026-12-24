import torch
from gaussian.types.gaussian_scene import GaussianScene

LEARNING_RATES = {
    "positions": 5e-3,
    "log_scales": 1e-2,
    "quaternions": 5e-3,
    "opacity_logits": 5e-2,
    "harmonics": 1e-2,
}


def create_optimizer(scene: GaussianScene) -> torch.optim.Adam:
    return torch.optim.Adam(
        [
            {"params": [parameter], "lr": LEARNING_RATES[name], "name": name}
            for name, parameter in scene.named_parameters()
        ],
        eps=1e-15,
    )
