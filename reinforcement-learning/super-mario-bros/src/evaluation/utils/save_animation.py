from pathlib import Path

import numpy as np
from PIL import Image


def save_animation(
    frames: list[np.ndarray],
    output_path: Path,
    frame_duration_ms: int = 70,
) -> None:
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=frame_duration_ms,
        loop=0,
    )
