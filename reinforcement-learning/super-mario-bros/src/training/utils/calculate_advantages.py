import torch
from training.types.rollout import Rollout


def calculate_advantages(
    rollout: Rollout,
    discount_factor: float,
    gae_lambda: float,
) -> torch.Tensor:
    r"""
    Generalized Advantage Estimation (GAE), computed backward in time.

    $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$
    $A_t = \delta_t + \gamma \lambda A_{t+1}$

    Both $V(s_{t+1})$ and $A_{t+1}$ are 0 when the episode ends at step t.
    """
    advantages = torch.zeros_like(rollout.rewards)
    next_advantages = torch.zeros_like(rollout.final_values)
    next_values = rollout.final_values
    for step in reversed(range(len(rollout.rewards))):
        is_continuing = 1.0 - rollout.dones[step]
        deltas = (
            rollout.rewards[step]
            + discount_factor * next_values * is_continuing
            - rollout.values[step]
        )
        next_advantages = (
            deltas + discount_factor * gae_lambda * is_continuing * next_advantages
        )
        advantages[step] = next_advantages
        next_values = rollout.values[step]
    return advantages
