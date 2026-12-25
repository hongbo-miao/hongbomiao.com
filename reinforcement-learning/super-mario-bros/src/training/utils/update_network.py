import torch
from network.actor_critic_network import ActorCriticNetwork
from torch.distributions import Categorical
from torch.nn import functional
from training.types.rollout import Rollout
from training.types.training_config import TrainingConfig
from training.utils.calculate_advantages import calculate_advantages


def update_network(
    network: ActorCriticNetwork,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    config: TrainingConfig,
) -> None:
    r"""
    Improve the network with the PPO clipped objective.

    $r = \pi_{\text{new}}(a|s) / \pi_{\text{old}}(a|s)$
    $L = -\min(r A, \text{clip}(r, 1 - \epsilon, 1 + \epsilon) A) + c_v (V - G)^2 - c_e H$
    """
    advantages = calculate_advantages(
        rollout,
        config.discount_factor,
        config.gae_lambda,
    )
    returns = (advantages + rollout.values).flatten()
    advantages = advantages.flatten()
    observations = rollout.observations.flatten(0, 1)
    actions = rollout.actions.flatten()
    old_log_probabilities = rollout.log_probabilities.flatten()

    for _ in range(config.epoch_count):
        permutation = torch.randperm(len(actions), device=actions.device)
        for indices in permutation.split(config.minibatch_size):
            logits, values = network(observations[indices])
            distribution = Categorical(logits=logits)
            ratios = torch.exp(
                distribution.log_prob(actions[indices])
                - old_log_probabilities[indices],
            )
            batch_advantages = advantages[indices]
            batch_advantages = (batch_advantages - batch_advantages.mean()) / (
                batch_advantages.std() + 1e-8
            )
            policy_loss = -torch.min(
                ratios * batch_advantages,
                ratios.clamp(1 - config.clip_range, 1 + config.clip_range)
                * batch_advantages,
            ).mean()
            value_loss = functional.mse_loss(values, returns[indices])
            loss = (
                policy_loss
                + config.value_loss_coefficient * value_loss
                - config.entropy_coefficient * distribution.entropy().mean()
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                network.parameters(),
                config.max_gradient_norm,
            )
            optimizer.step()
