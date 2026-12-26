import numpy as np
import pytest
from shared.types.camera import Camera
from shared.types.camera_frame import CameraFrame
from shared.utils.find_masks import color_mask, colors_for_words, find_masks


def test_red_cube_but_not_lit_table() -> None:
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[0, 0] = (217, 31, 31)  # cube
    image[0, 1] = (230, 182, 128)  # brightly lit wooden table
    assert color_mask(image, "red").tolist() == [[True, False], [False, False]]


@pytest.mark.parametrize(
    ("words", "colors"),
    [
        ("red cube", ("red",)),
        ("plate", ("white",)),
        ("cube", ("red", "green", "blue")),
        ("black bowl", ()),
    ],
)
def test_words_to_colors(words: str, colors: tuple[str, ...]) -> None:
    assert colors_for_words(words) == colors


def test_find_masks_skips_robot_pixels_and_sorts_largest_first() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    image[10:20, 10:20] = (217, 31, 31)
    image[30:33, 30:38] = (217, 31, 31)
    robot = np.zeros((40, 40), dtype=bool)
    robot[10:20, 15:20] = True
    frame = CameraFrame(
        image,
        np.ones((40, 40), dtype=np.float32),
        robot,
        Camera(np.eye(3), np.eye(4)),
    )
    masks = find_masks("agentview", frame, "red cube")
    assert [mask.area for mask in masks] == [50, 24]
    assert repr(masks[0]).startswith(
        f"Mask#{masks[0].id} agentview 'red cube' score 0.90",
    )
