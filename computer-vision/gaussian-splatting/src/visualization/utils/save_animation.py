from pathlib import Path

import torch
from PIL import Image


def save_animation(
    images: list[torch.Tensor],
    output_path: Path,
    frame_duration_ms: int = 60,
) -> None:
    frames = [
        Image.fromarray((image.clamp(0, 1) * 255).byte().cpu().numpy())
        for image in images
    ]
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
    )
