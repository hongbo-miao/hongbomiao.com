import math

import torch
from torch import nn


def initialize_layer[Layer: (nn.Conv2d, nn.Linear)](layer: Layer, gain: float) -> Layer:
    nn.init.orthogonal_(layer.weight, gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class ActorCriticNetwork(nn.Module):
    r"""
    One convolutional network with two heads.

    Input: the last 4 screens, shape [batch_size, 4, 84, 84], values 0 to 255
    Actor output: logits of $\pi(a|s)$, shape [batch_size, action_count]
    Critic output: $V(s)$, shape [batch_size]
    """

    def __init__(self, action_count: int) -> None:
        super().__init__()
        gain = math.sqrt(2)
        self.encoder = nn.Sequential(
            initialize_layer(nn.Conv2d(4, 32, kernel_size=8, stride=4), gain),
            nn.ReLU(),
            initialize_layer(nn.Conv2d(32, 64, kernel_size=4, stride=2), gain),
            nn.ReLU(),
            initialize_layer(nn.Conv2d(64, 64, kernel_size=3, stride=1), gain),
            nn.ReLU(),
            nn.Flatten(),
            initialize_layer(nn.Linear(64 * 7 * 7, 512), gain),
            nn.ReLU(),
        )
        # A small gain makes every action about equally likely at the start
        self.actor = initialize_layer(nn.Linear(512, action_count), 0.01)
        self.critic = initialize_layer(nn.Linear(512, 1), 1.0)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(observations.float() / 255.0)
        return self.actor(features), self.critic(features).squeeze(-1)
