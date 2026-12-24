import logging
from collections.abc import Callable

import torch
from camera.types.camera import Camera
from gaussian.types.gaussian_scene import GaussianScene
from gaussian.utils.render_gaussians import render_gaussians
from training.utils.calculate_psnr import calculate_psnr
from training.utils.calculate_ssim import calculate_ssim
from training.utils.create_optimizer import create_optimizer
from training.utils.densify_and_prune import densify_and_prune

logger = logging.getLogger(__name__)

SSIM_WEIGHT = 0.2
DENSIFY_INTERVAL = 100
FINAL_POSITION_LEARNING_RATE_RATIO = 0.01


def train_gaussian_scene(
    scene: GaussianScene,
    cameras: list[Camera],
    images: list[torch.Tensor],
    step_count: int,
    max_gaussian_count: int,
    on_step: Callable[[int], None] | None = None,
) -> None:
    optimizer = create_optimizer(scene)
    position_group = next(
        group for group in optimizer.param_groups if group["name"] == "positions"
    )
    initial_position_learning_rate = position_group["lr"]
    device = scene.positions.device
    gradient_sums = torch.zeros(scene.gaussian_count, device=device)
    visible_counts = torch.zeros(scene.gaussian_count, device=device)
    view_order: list[int] = []

    for step in range(1, step_count + 1):
        position_group["lr"] = (
            initial_position_learning_rate
            * FINAL_POSITION_LEARNING_RATE_RATIO ** (step / step_count)
        )
        if not view_order:
            view_order = torch.randperm(len(cameras)).tolist()
        view_index = view_order.pop()
        camera = cameras[view_index]
        target = images[view_index]

        image, projected = render_gaussians(scene, camera)
        projected.means.retain_grad()
        l1_loss = (image - target).abs().mean()
        ssim_loss = 1 - calculate_ssim(image, target)
        loss = (1 - SSIM_WEIGHT) * l1_loss + SSIM_WEIGHT * ssim_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Scaling by half the image size makes the threshold independent of the resolution.
        if projected.means.grad is not None:
            gradients = projected.means.grad.norm(dim=1) * camera.image_size / 2
            is_seen = gradients > 0
            gradient_sums[projected.indices] += gradients
            visible_counts[projected.indices] += is_seen

        # Stop adding Gaussians halfway, so that the rest of the training can refine them.
        if step % DENSIFY_INTERVAL == 0 and step <= step_count // 2:
            densify_and_prune(
                scene=scene,
                optimizer=optimizer,
                mean_gradients=gradient_sums / visible_counts.clamp(min=1),
                max_gaussian_count=max_gaussian_count,
            )
            gradient_sums = torch.zeros(scene.gaussian_count, device=device)
            visible_counts = torch.zeros(scene.gaussian_count, device=device)

        if step % DENSIFY_INTERVAL == 0:
            logger.info(
                f"Step {step}/{step_count}, loss: {loss.item():.4f}, "
                f"PSNR: {calculate_psnr(image, target):.1f} dB, "
                f"Gaussians: {scene.gaussian_count}",
            )
        if on_step is not None:
            on_step(step)
