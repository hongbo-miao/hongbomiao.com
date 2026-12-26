import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shared.constants.robot import MARK_COLOR, OUTLINE_COLOR
from shared.constants.world import IMAGE_SIZE
from shared.types.camera_frame import CameraFrame
from shared.types.mask import Mask


def draw_overlays(
    image: Image.Image,
    frame: CameraFrame,
    masks: list[Mask],
    marks: list[tuple],
    grid: bool,
) -> None:
    """Draw outlines, marks and a 50 px grid on a picture for robot.look()."""
    draw = ImageDraw.Draw(image)
    for mask in masks:
        edge_y, edge_x = np.nonzero(mask.pixels & ~ndimage.binary_erosion(mask.pixels))
        for x, y in zip(edge_x.tolist(), edge_y.tolist(), strict=True):
            draw.point((x, y), fill=OUTLINE_COLOR)
        draw.text(
            (int(edge_x.min()), max(0, int(edge_y.min()) - 12)),
            f"#{mask.id}",
            fill=OUTLINE_COLOR,
        )
    for kind, value, label in marks:
        pixel = (
            frame.camera.project(np.asarray(value, dtype=float))
            if kind == "world"
            else value
        )
        if pixel is None:
            continue
        x, y = pixel
        draw.line((x - 7, y, x + 7, y), fill=MARK_COLOR, width=2)
        draw.line((x, y - 7, x, y + 7), fill=MARK_COLOR, width=2)
        draw.text((x + 6, y + 4), str(label), fill=MARK_COLOR)
    if grid:
        for value in range(50, IMAGE_SIZE, 50):
            draw.line((value, 0, value, IMAGE_SIZE), fill="white")
            draw.line((0, value, IMAGE_SIZE, value), fill="white")
            draw.text((value + 2, 2), str(value), fill="white")
            draw.text((2, value + 2), str(value), fill="white")
