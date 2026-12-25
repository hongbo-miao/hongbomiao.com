import logging
from pathlib import Path

import torch
from evaluation.utils.evaluate_agent import evaluate_agent
from evaluation.utils.save_learning_curve import save_learning_curve
from network.actor_critic_network import ActorCriticNetwork
from training.types.training_config import TrainingConfig
from training.utils.get_device import get_device
from training.utils.train_agent import train_agent

logger = logging.getLogger(__name__)

OUTPUT_DIRECTORY = Path("output")
EVALUATION_EPISODE_COUNT = 20


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    config = TrainingConfig()
    device = get_device()
    logger.info(f"Training on level {config.level} with device {device}")

    def save_checkpoint(network: ActorCriticNetwork) -> None:
        # Replace the file in one step, so playing never loads a half-written agent
        temporary_path = OUTPUT_DIRECTORY / "agent.pt.tmp"
        torch.save(network.state_dict(), temporary_path)
        temporary_path.replace(OUTPUT_DIRECTORY / "agent.pt")

    network, episode_results = train_agent(config, device, save_checkpoint)
    save_learning_curve(episode_results, OUTPUT_DIRECTORY / "learning-curve.png")
    evaluate_agent(
        network,
        config.level,
        EVALUATION_EPISODE_COUNT,
        OUTPUT_DIRECTORY / "mario.gif",
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
