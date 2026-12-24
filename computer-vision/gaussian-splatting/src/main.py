import logging
import math
from pathlib import Path

import torch
from camera.utils.create_orbit_cameras import create_orbit_cameras
from gaussian.utils.create_random_gaussian_scene import create_random_gaussian_scene
from gaussian.utils.render_gaussians import render_gaussians
from scene.utils.render_scene_image import render_scene_image
from training.utils.calculate_psnr import calculate_psnr
from training.utils.get_device import get_device
from training.utils.train_gaussian_scene import train_gaussian_scene
from visualization.utils.save_animation import save_animation
from visualization.utils.save_comparison import save_comparison
from visualization.utils.save_ply import save_ply
from visualization.utils.save_progress import save_progress

logger = logging.getLogger(__name__)

OUTPUT_DIRECTORY = Path("output")
SEED = 42
IMAGE_SIZE = 128
TRAIN_VIEW_COUNT = 60
TEST_VIEW_COUNT = 4
INITIAL_GAUSSIAN_COUNT = 1000
MAX_GAUSSIAN_COUNT = 3000
STEP_COUNT = 1500
SNAPSHOT_STEPS = (1, 100, 300, 700, STEP_COUNT)
ANIMATION_FRAME_COUNT = 60


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    device = get_device()
    logger.info(f"Using device: {device}")

    train_cameras = create_orbit_cameras(
        camera_count=TRAIN_VIEW_COUNT,
        image_size=IMAGE_SIZE,
        min_elevation_degree=5,
        max_elevation_degree=75,
    )
    test_cameras = create_orbit_cameras(
        camera_count=TEST_VIEW_COUNT,
        image_size=IMAGE_SIZE,
        min_elevation_degree=15,
        max_elevation_degree=50,
        angle_step=math.tau / TEST_VIEW_COUNT,
    )
    train_images = [render_scene_image(camera).to(device) for camera in train_cameras]
    test_images = [render_scene_image(camera).to(device) for camera in test_cameras]
    train_cameras = [camera.to(device) for camera in train_cameras]
    test_cameras = [camera.to(device) for camera in test_cameras]

    scene = create_random_gaussian_scene(INITIAL_GAUSSIAN_COUNT, device)
    snapshots: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def take_snapshot(step: int) -> None:
        if step in SNAPSHOT_STEPS:
            snapshots[step] = render_gaussians(scene, test_cameras[0])[0]

    train_gaussian_scene(
        scene=scene,
        cameras=train_cameras,
        images=train_images,
        step_count=STEP_COUNT,
        max_gaussian_count=MAX_GAUSSIAN_COUNT,
        on_step=take_snapshot,
    )

    animation_cameras = create_orbit_cameras(
        camera_count=ANIMATION_FRAME_COUNT,
        image_size=IMAGE_SIZE,
        min_elevation_degree=30,
        max_elevation_degree=30,
        angle_step=math.tau / ANIMATION_FRAME_COUNT,
    )
    with torch.no_grad():
        renders = [render_gaussians(scene, camera)[0] for camera in test_cameras]
        frames = [
            render_gaussians(scene, camera.to(device))[0]
            for camera in animation_cameras
        ]
    psnr_values = [
        calculate_psnr(render, image)
        for render, image in zip(renders, test_images, strict=True)
    ]
    logger.info(f"Test PSNR: {sum(psnr_values) / len(psnr_values):.1f} dB")

    save_progress(snapshots, OUTPUT_DIRECTORY / "progress.png")
    save_comparison(test_images, renders, OUTPUT_DIRECTORY / "comparison.png")
    save_animation(frames, OUTPUT_DIRECTORY / "orbit.gif")
    save_ply(scene, OUTPUT_DIRECTORY / "scene.ply")
    logger.info(f"Saved results to {OUTPUT_DIRECTORY}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
