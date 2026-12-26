"""A color detector standing in for Fast-RUA's SAM3: it knows red, green, blue, white, cube, block and plate."""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from shared.constants.perception import MIN_MASK_PIXELS, SHAPE_COLORS
from shared.types.camera_frame import CameraFrame
from shared.types.mask import Mask


def color_mask(rgb: NDArray[np.uint8], color: str) -> NDArray[np.bool_]:
    red, green, blue = (rgb[..., channel].astype(np.int16) for channel in range(3))
    # Saturated colors only: the lit wooden table is reddish but has green at ~80 % of red.
    if color == "red":
        return (red > 80) & (green < 0.45 * red) & (blue < 0.45 * red)
    if color == "green":
        return (green > 70) & (red < 0.6 * green) & (blue < 0.6 * green)
    if color == "blue":
        return (blue > 80) & (red < 0.5 * blue) & (green < 0.7 * blue)
    if color == "white":
        low, high = rgb.min(axis=-1).astype(np.int16), rgb.max(axis=-1).astype(np.int16)
        return (low > 215) & (high - low < 25)
    message = f"unknown color {color!r}"
    raise ValueError(message)


def colors_for_words(words: str) -> tuple[str, ...]:
    """Return the colors to look for: a color word wins ("red cube"), else the colors of a known shape ("cube")."""
    lowered = words.lower()
    for color in ("red", "green", "blue", "white"):
        if color in lowered:
            return (color,)
    for shape, colors in SHAPE_COLORS.items():
        if shape in lowered:
            return colors
    return ()


def find_masks(camera: str, frame: CameraFrame, words: str) -> list[Mask]:
    """Every blob of the colors the words name in one picture (robot pixels removed), largest first."""
    masks = []
    for color in colors_for_words(words):
        labels, n_blobs = ndimage.label(
            color_mask(frame.rgb, color) & ~frame.robot_mask,
        )
        for index in range(1, n_blobs + 1):
            blob = labels == index
            if blob.sum() >= MIN_MASK_PIXELS:
                masks.append(Mask(camera, words, color, blob))
    return sorted(masks, key=lambda mask: -mask.area)


def mask_points(mask: Mask, frame: CameraFrame) -> NDArray[np.float64]:
    """3-D points of a mask's pixels, from the depth picture."""
    ys, xs = np.nonzero(mask.pixels)
    return frame.camera.backproject(
        np.stack([xs, ys], axis=1).astype(float),
        frame.depth[ys, xs].astype(float),
    )


def mask_center(mask: Mask, frames: dict[str, CameraFrame]) -> NDArray[np.float64]:
    """Return the median 3-D point of a mask, from its camera's depth picture."""
    return np.median(mask_points(mask, frames[mask.camera]), axis=0)
