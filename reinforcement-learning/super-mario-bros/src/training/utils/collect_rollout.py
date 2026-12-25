import numpy as np
import torch
from gymnasium.vector import VectorEnv
from network.actor_critic_network import ActorCriticNetwork
from torch.distributions import Categorical
from training.types.episode_result import EpisodeResult
from training.types.rollout import Rollout


@torch.no_grad()
def collect_rollout(
    network: ActorCriticNetwork,
    environments: VectorEnv,
    observations: np.ndarray,
    rollout_step_count: int,
    start_step: int,
) -> tuple[Rollout, np.ndarray, list[EpisodeResult]]:
    """Play all environments in parallel and record what happened."""
    device = next(network.parameters()).device
    records: dict[str, list[torch.Tensor]] = {
        "observations": [],
        "actions": [],
        "log_probabilities": [],
        "rewards": [],
        "values": [],
        "dones": [],
    }
    episode_results: list[EpisodeResult] = []

    for step in range(rollout_step_count):
        # Copy, because the environments reuse the same memory for every step
        observation_tensor = torch.tensor(observations, device=device)
        logits, values = network(observation_tensor)
        distribution = Categorical(logits=logits)
        actions = distribution.sample()
        observations, rewards, terminations, truncations, info = environments.step(
            actions.cpu().numpy(),
        )
        dones = terminations | truncations

        records["observations"].append(observation_tensor)
        records["actions"].append(actions)
        records["log_probabilities"].append(distribution.log_prob(actions))
        records["values"].append(values)
        records["rewards"].append(
            torch.tensor(rewards, dtype=torch.float32, device=device),
        )
        records["dones"].append(torch.tensor(dones, dtype=torch.float32, device=device))

        episode_results.extend(
            EpisodeResult(
                step=start_step + (step + 1) * environments.num_envs,
                distance=int(info["final_info"]["distance"][index]),
                is_cleared=bool(info["final_info"]["is_cleared"][index]),
            )
            for index in np.flatnonzero(dones)
        )

    _, final_values = network(torch.tensor(observations, device=device))
    rollout = Rollout(
        **{name: torch.stack(tensors) for name, tensors in records.items()},
        final_values=final_values,
    )
    return rollout, observations, episode_results
