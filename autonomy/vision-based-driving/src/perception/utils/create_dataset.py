import logging
from pathlib import Path

import numpy as np
from perception.types.segmentation_dataset import SegmentationDataset
from perception.utils.collect_images import collect_images
from shared.utils.run_in_processes import run_in_processes
from simulation.types.camera_config import CameraConfig

logger = logging.getLogger(__name__)

IMAGE_COUNT_PER_ROAD = 40


def create_dataset(
    camera_config: CameraConfig,
    seeds: range,
    dataset_path: Path,
) -> SegmentationDataset:
    """Collect images from many roads, or load them if an earlier run already did."""
    if not dataset_path.exists():
        results = {}
        for index, result in run_in_processes(
            collect_images,
            [(camera_config, seed, IMAGE_COUNT_PER_ROAD) for seed in seeds],
        ):
            results[index] = result
            logger.info(f"Collected images from {len(results)} of {len(seeds)} roads")
        np.savez_compressed(
            dataset_path,
            images=np.concatenate([results[index][0] for index in sorted(results)]),
            labels=np.concatenate([results[index][1] for index in sorted(results)]),
        )
    with np.load(dataset_path) as dataset:
        return SegmentationDataset(images=dataset["images"], labels=dataset["labels"])
