import torch
from camera.types.camera import Camera
from gaussian.types.gaussian_scene import GaussianScene
from gaussian.types.projected_gaussians import ProjectedGaussians

NEAR_DEPTH = 0.1
MIN_PIXEL_VARIANCE = 0.3


def project_gaussians(scene: GaussianScene, camera: Camera) -> ProjectedGaussians:
    r"""
    Project 3D Gaussians to 2D Gaussians on the image.

    A perspective projection does not map a Gaussian to a Gaussian, so it is
    replaced by its linear approximation at the center, the Jacobian $J$:
    $\Sigma' = J W \Sigma W^T J^T$
    """
    positions = scene.positions @ camera.rotation.T + camera.translation
    depths = positions[:, 2].detach()
    order = depths.argsort()
    indices = order[depths[order] > NEAR_DEPTH]

    x, y, z = positions[indices].unbind(dim=-1)
    focal_length = camera.focal_length
    means = (
        torch.stack([focal_length * x / z, focal_length * y / z], dim=-1)
        + camera.image_size / 2
    )

    zeros = torch.zeros_like(z)
    jacobians = torch.stack(
        [
            torch.stack([focal_length / z, zeros, -focal_length * x / z**2], dim=-1),
            torch.stack([zeros, focal_length / z, -focal_length * y / z**2], dim=-1),
        ],
        dim=1,
    )  # (visible_count, 2, 3)
    transforms = jacobians @ camera.rotation
    covariances = transforms @ scene.covariances[indices] @ transforms.transpose(1, 2)
    # Keep every ellipse about a pixel wide, so that small ones do not slip between pixels.
    covariances = covariances + MIN_PIXEL_VARIANCE * torch.eye(2, device=z.device)
    return ProjectedGaussians(indices=indices, means=means, covariances=covariances)
