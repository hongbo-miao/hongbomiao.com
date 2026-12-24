import torch
from gaussian.types.gaussian_scene import GaussianScene
from training.utils.create_optimizer import create_optimizer
from training.utils.densify_and_prune import densify_and_prune


class TestDensifyAndPrune:
    def test_clones_small_splits_large_and_removes_transparent(self) -> None:
        small, large, transparent, settled = 0.01, 0.4, 0.01, 0.02
        scales = torch.tensor([small, large, transparent, settled])
        scene = GaussianScene(
            positions=torch.zeros(4, 3),
            log_scales=scales.log()[:, None].repeat(1, 3),
            quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1),
            opacity_logits=torch.tensor([0.0, 0.0, -10.0, 0.0]),
            harmonics=torch.zeros(4, 4, 3),
        )

        densify_and_prune(
            scene=scene,
            optimizer=create_optimizer(scene),
            mean_gradients=torch.tensor([1.0, 1.0, 1.0, 0.0]),
            max_gaussian_count=10,
        )

        torch.testing.assert_close(
            scene.scales[:, 0].detach(),
            torch.tensor([small, settled, small, large / 1.6, large / 1.6]),
        )
