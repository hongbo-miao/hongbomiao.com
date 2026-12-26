import argparse
import logging
from pathlib import Path

from evaluation.utils.record_drive import record_drive
from simulation.types.camera_config import CameraConfig

OUTPUT_DIRECTORY = Path("output")


def main() -> None:
    """Drive one road with the network that was saved by the last training."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed",
        type=int,
        default=3000,
        help="Each seed is a different road",
    )
    arguments = parser.parse_args()
    record_drive(
        arguments.seed,
        CameraConfig(),
        OUTPUT_DIRECTORY / "network.pt",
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
