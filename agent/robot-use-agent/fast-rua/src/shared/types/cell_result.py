from dataclasses import dataclass

from PIL import Image


@dataclass
class CellResult:
    text: str
    pictures: list[tuple[str, Image.Image]]  # (caption, image)
