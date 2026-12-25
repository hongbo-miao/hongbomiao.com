import gymnasium as gym
import numpy as np
import torch
from evaluation.types.episode_recording import EpisodeRecording
from network.actor_critic_network import ActorCriticNetwork
from torch.distributions import Categorical


@torch.no_grad()
def play_episode(
    network: ActorCriticNetwork,
    environment: gym.Env,
) -> EpisodeRecording:
    device = next(network.parameters()).device
    observation, info = environment.reset()
    frames = [np.array(environment.render())]
    is_done = False
    while not is_done:
        logits, _ = network(torch.tensor(np.array(observation), device=device)[None])
        action = int(Categorical(logits=logits).sample().item())
        observation, _, is_terminated, is_truncated, info = environment.step(action)
        frames.append(np.array(environment.render()))
        is_done = is_terminated or is_truncated
    return EpisodeRecording(
        frames=frames,
        distance=info["distance"],
        is_cleared=info["is_cleared"],
    )
