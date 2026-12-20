"""Settings and CSV output shared by every stack's src/main.py."""

import argparse
import csv
import logging
import math
from pathlib import Path

from scene_publisher import PUBLISHERS, Pose, create_scene_publisher

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
SCENE_XML = ROOT / "shared" / "scene.xml"
RESULTS_DIR = ROOT / "output"

DT = 0.002  # seconds per physics step
DURATION = 3.0  # seconds simulated
STEPS = round(DURATION / DT)
FPS = 30  # video and viewer frame rate
INITIAL_ANGLE = math.radians(60.0)  # pendulum release angle
PIVOT_Z = 1.5
ARM_LENGTH = 0.5
BOX_HALF_SIZE = 0.1


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def pendulum_angle_from_bob(bob_x: float, bob_z: float) -> float:
    """Hinge angle from the bob's position; positive swings the bob toward -x, like the +y hinge."""
    return math.atan2(-bob_x, PIVOT_Z - bob_z)


def add_scene_publisher_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scene-publisher",
        choices=PUBLISHERS,
        default="none",
        help="also stream the run to a visualizer",
    )


class Recorder:
    def __init__(self, stack: str, scene_publisher: str = "none") -> None:
        self.stack = stack
        self.rows: list[tuple[float, float, float]] = []
        self.publisher = create_scene_publisher(scene_publisher, stack)

    def add(
        self,
        t: float,
        pendulum_angle: float,
        box_z: float,
        poses: dict[str, Pose] | None = None,
    ) -> None:
        self.rows.append((t, pendulum_angle, box_z))
        self.publisher.log_frame(
            t,
            poses or {},
            {"pendulum_angle": pendulum_angle, "box_z": box_z},
        )

    def save(self) -> Path:
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{self.stack}.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "pendulum_angle", "box_z"])
            writer.writerows(self.rows)
        logger.info(f"Wrote {path} ({len(self.rows)} rows)")
        self.publisher.close()
        return path


def save_video(stack: str, frames: list) -> Path:
    import imageio.v3 as iio  # noqa: PLC0415 - only the stack's own environment has imageio

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{stack}.mp4"
    iio.imwrite(path, frames, fps=FPS)
    logger.info(f"Wrote {path}")
    return path
