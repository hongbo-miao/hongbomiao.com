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
    recordings = [play_episode(network, environment) for _ in range(episode_count)]
    environment.close()

    cleared_count = sum(recording.is_cleared for recording in recordings)
    logger.info(f"Cleared level {level} in {cleared_count} of {episode_count} episodes")
    best_recording = max(
        recordings,
        key=lambda recording: (recording.is_cleared, recording.distance),
    )
    save_animation(best_recording.frames, animation_path)
    logger.info(f"Saved the best episode to {animation_path}")
