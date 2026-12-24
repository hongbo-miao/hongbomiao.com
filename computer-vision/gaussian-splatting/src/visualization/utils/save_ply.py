from pathlib import Path

import torch
from gaussian.types.gaussian_scene import GaussianScene


@torch.no_grad()
def save_ply(scene: GaussianScene, output_path: Path) -> None:
    """Save in the layout of the original 3DGS code, which most splat viewers can open."""
    harmonics = scene.harmonics
    # Viewers expect all red coefficients first, then green, then blue.
    rest_harmonics = harmonics[:, 1:].transpose(1, 2).flatten(start_dim=1)
    columns = torch.cat(
        [
            scene.positions,
            torch.zeros_like(scene.positions),
            harmonics[:, 0],
            rest_harmonics,
            scene.opacity_logits[:, None],
            scene.log_scales,
            torch.nn.functional.normalize(scene.quaternions, dim=-1),
        ],
        dim=1,
    )
    property_names = [
        *("x", "y", "z", "nx", "ny", "nz"),
        *(f"f_dc_{index}" for index in range(3)),
        *(f"f_rest_{index}" for index in range(rest_harmonics.shape[1])),
        "opacity",
        *(f"scale_{index}" for index in range(3)),
        *(f"rot_{index}" for index in range(4)),
    ]
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {scene.gaussian_count}",
            *(f"property float {name}" for name in property_names),
            "end_header\n",
        ],
    )
    output_path.write_bytes(
        header.encode() + columns.cpu().numpy().astype("<f4").tobytes(),
    )
