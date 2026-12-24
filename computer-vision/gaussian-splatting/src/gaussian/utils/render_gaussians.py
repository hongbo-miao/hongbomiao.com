import torch
from camera.types.camera import Camera
from gaussian.types.gaussian_scene import GaussianScene
from gaussian.types.projected_gaussians import ProjectedGaussians
from gaussian.utils.composite_tile import composite_tile
from gaussian.utils.evaluate_harmonics import evaluate_harmonics
from gaussian.utils.invert_2x2 import invert_2x2
from gaussian.utils.project_gaussians import project_gaussians

TILE_SIZE = 16
CUTOFF_STANDARD_DEVIATIONS = 3


def render_gaussians(
    scene: GaussianScene,
    camera: Camera,
) -> tuple[torch.Tensor, ProjectedGaussians]:
    """Render an image of shape (image_size, image_size, 3) on a white background."""
    device = scene.positions.device
    background = torch.ones(3, device=device)
    projected = project_gaussians(scene, camera)
    means = projected.means
    opacities = scene.opacities[projected.indices]
    directions = torch.nn.functional.normalize(
        scene.positions[projected.indices].detach() - camera.position,
        dim=-1,
    )
    colors = evaluate_harmonics(scene.harmonics[projected.indices], directions)
    inverse_covariances = invert_2x2(projected.covariances)

    variances = projected.covariances.detach().diagonal(dim1=1, dim2=2)
    radii = CUTOFF_STANDARD_DEVIATIONS * variances.sqrt()
    box_min = means.detach() - radii
    box_max = means.detach() + radii

    # Each tile blends only the Gaussians that touch it, which is what makes splatting fast.
    rows = []
    for top in range(0, camera.image_size, TILE_SIZE):
        tiles = []
        for left in range(0, camera.image_size, TILE_SIZE):
            bottom = min(top + TILE_SIZE, camera.image_size)
            right = min(left + TILE_SIZE, camera.image_size)
            is_in_tile = (
                (box_max[:, 0] > left)
                & (box_min[:, 0] < right)
                & (box_max[:, 1] > top)
                & (box_min[:, 1] < bottom)
            )
            tile_indices = is_in_tile.nonzero().squeeze(dim=1)
            if tile_indices.numel() == 0:
                tiles.append(background.expand(bottom - top, right - left, 3))
                continue
            y, x = torch.meshgrid(
                torch.arange(top, bottom, device=device) + 0.5,
                torch.arange(left, right, device=device) + 0.5,
                indexing="ij",
            )
            tile = composite_tile(
                pixels=torch.stack([x, y], dim=-1).reshape(-1, 2),
                means=means[tile_indices],
                inverse_covariances=inverse_covariances[tile_indices],
                opacities=opacities[tile_indices],
                colors=colors[tile_indices],
                background=background,
            )
            tiles.append(tile.reshape(bottom - top, right - left, 3))
        rows.append(torch.cat(tiles, dim=1))
    return torch.cat(rows, dim=0), projected
