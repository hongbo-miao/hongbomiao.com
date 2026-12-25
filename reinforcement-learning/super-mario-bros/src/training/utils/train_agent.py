import logging
import time
from collections.abc import Callable
from functools import partial

import torch
from environment.utils.create_environment import create_environment
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from network.actor_critic_network import ActorCriticNetwork
from training.types.episode_result import EpisodeResult
from training.types.training_config import TrainingConfig
from training.utils.collect_rollout import collect_rollout
from training.utils.update_network import update_network

logger = logging.getLogger(__name__)

LOG_INTERVAL = 10
RECENT_EPISODE_COUNT = 50


def train_agent(
    config: TrainingConfig,
    device: torch.device,
    on_checkpoint: Callable[[ActorCriticNetwork], None] | None = None,
) -> tuple[ActorCriticNetwork, list[EpisodeResult]]:
    torch.manual_seed(config.seed)
    # Spawn is the only start method that is safe on macOS, so use it everywhere
    environments = AsyncVectorEnv(
        [partial(create_environment, config.level)] * config.environment_count,
        context="spawn",
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    try:
        network = ActorCriticNetwork(len(SIMPLE_MOVEMENT)).to(device)
        optimizer = torch.optim.Adam(
            network.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
        )
        steps_per_update = config.rollout_step_count * config.environment_count
        update_count = max(1, config.total_step_count // steps_per_update)
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.05,
            total_iters=update_count,
        )
        episode_results: list[EpisodeResult] = []
        observations, _ = environments.reset(seed=config.seed)
        start_time = time.perf_counter()

        for update in range(1, update_count + 1):
            rollout, observations, new_results = collect_rollout(
                network,
                environments,
                observations,
                config.rollout_step_count,
                start_step=(update - 1) * steps_per_update,
            )
            episode_results.extend(new_results)
            update_network(network, optimizer, rollout, config)
            scheduler.step()

            if update % LOG_INTERVAL == 0 or update == update_count:
                step = update * steps_per_update
                recent_results = episode_results[-RECENT_EPISODE_COUNT:]
                recent_count = max(1, len(recent_results))
                distance = sum(r.distance for r in recent_results) / recent_count
                clear_rate = sum(r.is_cleared for r in recent_results) / recent_count
                logger.info(
                    f"Step {step:,}/{update_count * steps_per_update:,} | "
                    f"distance {distance:.0f} | "
                    f"level cleared {clear_rate:.0%} | "
                    f"{step / (time.perf_counter() - start_time):.0f} steps/s",
                )
                if on_checkpoint is not None:
                    on_checkpoint(network)
    finally:
        environments.close()
    return network, episode_results
