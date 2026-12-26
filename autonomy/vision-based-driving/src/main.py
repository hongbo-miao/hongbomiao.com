import logging
from pathlib import Path

import torch
from evaluation.utils.evaluate_driving import evaluate_driving
from evaluation.utils.record_drive import record_drive
from perception.types.training_config import TrainingConfig
from perception.utils.create_dataset import create_dataset
from perception.utils.get_device import get_device
from perception.utils.train_segmentation_network import train_segmentation_network
from simulation.types.camera_config import CameraConfig

logger = logging.getLogger(__name__)

OUTPUT_DIRECTORY = Path("output")
# Each seed is a different road, so the test roads are new to the network
TRAINING_SEEDS = range(1000, 1040)
VALIDATION_SEEDS = range(2000, 2005)
TEST_SEEDS = range(3000, 3020)


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    camera_config = CameraConfig()
    training_dataset = create_dataset(
        camera_config,
        TRAINING_SEEDS,
        OUTPUT_DIRECTORY / "training-dataset.npz",
    )
    validation_dataset = create_dataset(
        camera_config,
        VALIDATION_SEEDS,
        OUTPUT_DIRECTORY / "validation-dataset.npz",
    )

    device = get_device()
    logger.info(
        f"Training on {len(training_dataset.images)} images with device {device}",
    )
    network = train_segmentation_network(
        training_dataset,
        validation_dataset,
        TrainingConfig(),
        device,
    )
    network_path = OUTPUT_DIRECTORY / "network.pt"
    torch.save(network.state_dict(), network_path)

    evaluate_driving(TEST_SEEDS, camera_config, network_path)
    record_drive(
        TEST_SEEDS[0],
        camera_config,
        network_path,
        OUTPUT_DIRECTORY / "drive.mp4",
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        # MetaDrive already sets up logging when it is imported
        force=True,
    )
    main()
