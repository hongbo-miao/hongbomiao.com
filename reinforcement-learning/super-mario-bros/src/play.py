import logging
from pathlib import Path

import torch
from evaluation.utils.evaluate_agent import evaluate_agent
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from network.actor_critic_network import ActorCriticNetwork
from training.types.training_config import TrainingConfig
from training.utils.get_device import get_device

OUTPUT_DIRECTORY = Path("output")
EPISODE_COUNT = 5


def main() -> None:
    """Play with the agent that was saved by the last training."""
    device = get_device()
    network = ActorCriticNetwork(len(SIMPLE_MOVEMENT)).to(device)
    network.load_state_dict(
        torch.load(
            OUTPUT_DIRECTORY / "agent.pt",
            map_location=device,
            weights_only=True,
        ),
    )
    evaluate_agent(
        network,
        TrainingConfig().level,
        EPISODE_COUNT,
        OUTPUT_DIRECTORY / "mario.gif",
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
