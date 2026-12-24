import pytest
import torch
from camera.utils.create_orbit_cameras import create_orbit_cameras
from gaussian.utils.create_random_gaussian_scene import create_random_gaussian_scene
from gaussian.utils.render_gaussians import render_gaussians
from scene.utils.render_scene_image import render_scene_image
from training.utils import train_gaussian_scene as train_module
from training.utils.calculate_psnr import calculate_psnr


class TestTrainGaussianScene:
    def test_render_gets_closer_to_photo(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(train_module, "DENSIFY_INTERVAL", 10)
        torch.manual_seed(42)
        cameras = create_orbit_cameras(
            camera_count=4,
            image_size=32,
            min_elevation_degree=20,
            max_elevation_degree=50,
        )
        images = [render_scene_image(camera) for camera in cameras]
        scene = create_random_gaussian_scene(200, torch.device("cpu"))
        initial_psnr = calculate_psnr(
            render_gaussians(scene, cameras[0])[0],
            images[0],
        )

        train_module.train_gaussian_scene(
            scene=scene,
            cameras=cameras,
            images=images,
            step_count=40,
            max_gaussian_count=300,
        )

        psnr = calculate_psnr(render_gaussians(scene, cameras[0])[0], images[0])
        assert psnr > initial_psnr + 3
        assert scene.gaussian_count <= 300
