import torch
from camera.types.camera import Camera

# The world has y down, so a sphere resting on the floor (y = 0) has center y = -radius.
SPHERE_CENTERS = torch.tensor(
    [[-0.55, -0.5, 0.1], [0.55, -0.4, 0.35], [0.3, -0.25, -0.6]],
)
SPHERE_RADII = torch.tensor([0.5, 0.4, 0.25])
SPHERE_COLORS = torch.tensor([[0.85, 0.2, 0.2], [0.2, 0.4, 0.85], [0.95, 0.7, 0.1]])
STRIPED_SPHERE_INDEX = 1
FLOOR_RADIUS = 1.4
LIGHT_DIRECTION = torch.nn.functional.normalize(
    torch.tensor([0.4, -1.0, -0.5]),
    dim=0,
)
AMBIENT_LIGHT = 0.35
SPECULAR_STRENGTH = 0.5
SHININESS = 30
SURFACE_OFFSET = 1e-3


def intersect_spheres(origins: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Return the distance along each ray to each sphere, infinite for a miss."""
    offsets = origins[:, None] - SPHERE_CENTERS  # (ray_count, sphere_count, 3)
    half_b = (offsets * directions[:, None]).sum(dim=-1)
    c = offsets.square().sum(dim=-1) - SPHERE_RADII.square()
    discriminant = half_b.square() - c
    distances = -half_b - discriminant.clamp(min=0).sqrt()
    is_hit = (discriminant > 0) & (distances > 0)
    return torch.where(is_hit, distances, torch.inf)


def render_scene_image(camera: Camera, samples_per_axis: int = 3) -> torch.Tensor:
    """Ray trace the example scene, as a stand-in for photos taken by a real camera."""
    size = camera.image_size * samples_per_axis
    coordinates = (torch.arange(size) + 0.5) / samples_per_axis - camera.image_size / 2
    y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
    directions_camera = torch.stack(
        [x, y, torch.full_like(x, camera.focal_length)],
        dim=-1,
    ).reshape(-1, 3)
    directions = torch.nn.functional.normalize(
        directions_camera @ camera.rotation,
        dim=-1,
    )
    origins = camera.position.expand_as(directions)

    sphere_distances, sphere_indices = intersect_spheres(origins, directions).min(dim=1)
    floor_distances = -origins[:, 1] / directions[:, 1]
    floor_points = origins + floor_distances[:, None] * directions
    is_floor_hit = (floor_distances > 0) & (
        floor_points[:, [0, 2]].norm(dim=-1) < FLOOR_RADIUS
    )
    floor_distances = torch.where(is_floor_hit, floor_distances, torch.inf)

    is_sphere = sphere_distances < floor_distances
    distances = torch.minimum(sphere_distances, floor_distances)
    is_hit = distances.isfinite()
    points = origins + torch.where(is_hit, distances, 0.0)[:, None] * directions

    sphere_normals = torch.nn.functional.normalize(
        points - SPHERE_CENTERS[sphere_indices],
        dim=-1,
    )
    floor_normal = torch.tensor([0.0, -1.0, 0.0])
    normals = torch.where(is_sphere[:, None], sphere_normals, floor_normal)

    sphere_colors = SPHERE_COLORS[sphere_indices]
    is_white_stripe = (sphere_indices == STRIPED_SPHERE_INDEX) & (
        torch.sin(points[:, 1] * 25) > 0
    )
    sphere_colors = torch.where(is_white_stripe[:, None], 0.95, sphere_colors)
    is_light_tile = (points[:, [0, 2]] / 0.35).floor().sum(dim=-1) % 2 == 0
    floor_colors = torch.where(is_light_tile[:, None], 0.8, 0.3).expand(-1, 3)
    base_colors = torch.where(is_sphere[:, None], sphere_colors, floor_colors)

    is_in_shadow = (
        intersect_spheres(
            points + SURFACE_OFFSET * normals,
            LIGHT_DIRECTION.expand_as(points),
        )
        .isfinite()
        .any(dim=1)
    )
    light = torch.where(is_in_shadow, 0.0, (normals @ LIGHT_DIRECTION).clamp(min=0))
    half_vectors = torch.nn.functional.normalize(LIGHT_DIRECTION - directions, dim=-1)
    highlights = (normals * half_vectors).sum(dim=-1).clamp(min=0) ** SHININESS
    highlights = torch.where(is_sphere & (light > 0), highlights, 0.0)
    colors = (
        base_colors * (AMBIENT_LIGHT + (1 - AMBIENT_LIGHT) * light)[:, None]
        + SPECULAR_STRENGTH * highlights[:, None]
    ).clamp(max=1)
    colors = torch.where(is_hit[:, None], colors, 1.0)

    image = colors.reshape(size, size, 3).permute(2, 0, 1)
    return torch.nn.functional.avg_pool2d(image, samples_per_axis).permute(1, 2, 0)
