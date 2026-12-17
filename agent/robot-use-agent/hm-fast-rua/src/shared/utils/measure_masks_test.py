import math

import numpy as np
import pytest
from shared.types.errors import NotFoundError
from shared.utils.measure_masks import footprint, not_found


def rectangle_points(length: float, width: float, angle_deg: float) -> np.ndarray:
    xs, ys = np.meshgrid(
        np.linspace(-length / 2, length / 2, 30),
        np.linspace(-width / 2, width / 2, 15),
    )
    angle = math.radians(angle_deg)
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
    )
    return np.stack([xs.ravel(), ys.ravel()], axis=1) @ rotation.T


@pytest.mark.parametrize("angle_deg", [0, 30, -40, 75])
def test_fingers_close_across_the_narrow_side(angle_deg: float) -> None:
    length, width, yaw = footprint(rectangle_points(0.06, 0.03, angle_deg))
    assert yaw is not None
    assert abs((yaw - angle_deg + 90) % 180 - 90) <= 1.0
    assert (length, width) == (
        pytest.approx(0.06, abs=0.002),
        pytest.approx(0.03, abs=0.002),
    )


def test_round_footprint_has_no_yaw() -> None:
    angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    radii = np.sqrt(np.linspace(0, 1, 400)) * 0.05
    assert (
        footprint(
            np.stack([radii * np.cos(angles * 7), radii * np.sin(angles * 7)], axis=1),
        )[2]
        is None
    )


def test_not_found_raises_on_center() -> None:
    thing = not_found("black bowl", "no 'black bowl' outlined in agentview, wrist")
    assert (
        repr(thing)
        == "Thing 'black bowl'  NOT FOUND: no 'black bowl' outlined in agentview, wrist"
    )
    with pytest.raises(NotFoundError):
        _ = thing.center
