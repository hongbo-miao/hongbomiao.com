import logging
from pathlib import Path

from environment.utils.create_environment import create_environment
from evaluation.utils.play_episode import play_episode
from evaluation.utils.save_animation import save_animation
from network.actor_critic_network import ActorCriticNetwork

logger = logging.getLogger(__name__)


def evaluate_agent(
    network: ActorCriticNetwork,
    level: str,
    episode_count: int,
    animation_path: Path,
) -> None:
    """Play several episodes and save the one that got farthest."""
    environment = create_environment(level)
    best_recording = play_episode(network, environment)
    cleared_count = int(best_recording.is_cleared)
    for _ in range(episode_count - 1):
        recording = play_episode(network, environment)
        cleared_count += recording.is_cleared
        if recording.distance > best_recording.distance:
            best_recording = recording
    environment.close()

    logger.info(f"Cleared level {level} in {cleared_count} of {episode_count} episodes")
    save_animation(best_recording.frames, animation_path)
    logger.info(f"Saved the best episode to {animation_path}")
