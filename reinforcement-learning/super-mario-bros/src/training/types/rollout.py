from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Rollout:
    """Experience from all environments, each tensor shaped [step_count, environment_count, ...]."""

    observations: torch.Tensor
    actions: torch.Tensor
    log_probabilities: torch.Tensor
    rewards: torch.Tensor
    values: torch.Tensor
    dones: torch.Tensor
    final_values: torch.Tensor  # Shape [environment_count]
