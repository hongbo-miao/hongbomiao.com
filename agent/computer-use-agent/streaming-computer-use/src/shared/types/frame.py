from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class Frame:
    image: Image.Image
    captured_at: float
