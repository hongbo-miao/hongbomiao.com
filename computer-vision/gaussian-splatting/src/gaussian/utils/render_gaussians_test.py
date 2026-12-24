import torch
from camera.types.camera import Camera
from gaussian.types.gaussian_scene import GaussianScene
from gaussian.utils.evaluate_harmonics import HARMONICS_CONSTANT_0
from gaussian.utils.render_gaussians import render_gaussians

RED = [1.0, 0.0, 0.0]
BLUE = [0.0, 0.0, 1.0]


class TestRenderGaussians:
    def test_nearer_gaussian_hides_farther_one(self) -> None:
        camera = Camera(
            rotation=torch.eye(3),
            translation=torch.zeros(3),
            focal_length=32.0,
            image_size=32,
        )
        harmonics = torch.zeros(2, 4, 3)
        harmonics[:, 0] = (torch.tensor([BLUE, RED]) - 0.5) / HARMONICS_CONSTANT_0
        scene = GaussianScene(
            positions=torch.tensor([[0.0, 0.0, 4.0], [0.0, 0.0, 2.0]]),
            log_scales=torch.full((2, 3), 0.2).log(),
            quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
            opacity_logits=torch.full((2,), 10.0),
            harmonics=harmonics,
        )

        image, projected = render_gaussians(scene, camera)

        assert image.shape == (32, 32, 3)
        assert projected.indices.tolist() == [1, 0]
        torch.testing.assert_close(
            image[16, 16],
            torch.tensor(RED),
            atol=0.05,
            rtol=0,
        )
        torch.testing.assert_close(image[0, 0], torch.ones(3))
