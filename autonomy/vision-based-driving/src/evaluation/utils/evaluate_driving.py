import logging
from pathlib import Path

import numpy as np
from driving.types.drive_result import DriveOutcome, DriveResult
from driving.types.perception_mode import PerceptionMode
from driving.utils.drive_road import drive_road
from shared.utils.run_in_processes import run_in_processes
from simulation.types.camera_config import CameraConfig

logger = logging.getLogger(__name__)


def evaluate_driving(
    seeds: range,
    camera_config: CameraConfig,
    network_path: Path,
) -> dict[PerceptionMode, list[DriveResult]]:
    """Drive the same roads with each kind of perception, to see how much the camera costs."""
    drives = [
        (seed, perception_mode) for perception_mode in PerceptionMode for seed in seeds
    ]
    results: dict[PerceptionMode, list[DriveResult]] = {
        mode: [] for mode in PerceptionMode
    }
    for index, result in run_in_processes(
        drive_road,
        [
            (seed, perception_mode, camera_config, network_path)
            for seed, perception_mode in drives
        ],
    ):
        seed, perception_mode = drives[index]
        results[perception_mode].append(result)
        logger.info(
            f"Road {seed}, {perception_mode} perception: {result.outcome} "
            f"after {result.distance_m:.0f} m",
        )
    for perception_mode, mode_results in results.items():
        log_summary(perception_mode, mode_results)
    return results


def log_summary(perception_mode: PerceptionMode, results: list[DriveResult]) -> None:
    arrived_count = sum(result.outcome == DriveOutcome.ARRIVED for result in results)
    logger.info(
        f"{perception_mode} perception: arrived on {arrived_count} of {len(results)} roads, "
        f"average distance {np.mean([result.distance_m for result in results]):.0f} m, "
        f"average lane offset {np.mean([result.mean_lane_offset_m for result in results]):.2f} m, "
        f"average perception error "
        f"{np.mean([result.mean_perception_error_m for result in results]):.2f} m",
    )
