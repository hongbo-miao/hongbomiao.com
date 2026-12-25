from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from training.types.episode_result import EpisodeResult

WINDOW_SIZE = 50


def save_learning_curve(
    episode_results: list[EpisodeResult],
    output_path: Path,
) -> None:
    window_size = min(WINDOW_SIZE, len(episode_results))
    window = np.ones(window_size) / window_size
    steps = [result.step for result in episode_results]
    distances = [result.distance for result in episode_results]
    clear_rates = [100.0 * result.is_cleared for result in episode_results]

    figure, (distance_axis, clear_axis) = plt.subplots(
        2,
        1,
        figsize=(8, 6),
        sharex=True,
        layout="constrained",
    )
    distance_axis.scatter(steps, distances, s=4, alpha=0.2, label="Episode")
    distance_axis.plot(
        steps[window_size - 1 :],
        np.convolve(distances, window, mode="valid"),
        label=f"Average of {window_size} episodes",
    )
    distance_axis.set_ylabel("Distance (pixels)")
    distance_axis.legend(loc="lower right")
    clear_axis.plot(
        steps[window_size - 1 :],
        np.convolve(clear_rates, window, mode="valid"),
    )
    clear_axis.set_ylabel("Level cleared (%)")
    clear_axis.set_ylim(0, 100)
    clear_axis.set_xlabel("Training step")
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
