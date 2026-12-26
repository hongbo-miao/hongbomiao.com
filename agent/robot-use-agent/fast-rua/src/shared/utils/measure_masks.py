import math
from itertools import count

import numpy as np
from numpy.typing import NDArray
from shared.constants.perception import MIN_MASK_PIXELS, ROUND_AREA_RATIO
from shared.types.camera_frame import CameraFrame
from shared.types.mask import Mask
from shared.types.thing import Thing
from shared.utils.find_masks import mask_points

_thing_ids = count(1)


def footprint(points_xy: NDArray[np.float64]) -> tuple[float, float, float | None]:
    """Length, width and grip yaw of the smallest rotated rectangle around a footprint; round: yaw None."""
    rectangles = []  # (area, angle, extent along the angle, extent across it)
    for angle_deg in range(90):
        angle = math.radians(angle_deg)
        along = float(np.ptp(points_xy @ [math.cos(angle), math.sin(angle)]))
        across = float(np.ptp(points_xy @ [-math.sin(angle), math.cos(angle)]))
        rectangles.append((along * across, angle_deg, along, across))
    smallest, largest = min(rectangles), max(rectangles)
    _, angle_deg, along, across = smallest
    length, width = max(along, across), min(along, across)
    if largest[0] < ROUND_AREA_RATIO * smallest[0]:
        return length, width, None
    narrow_direction = angle_deg if along < across else angle_deg + 90
    # At yaw 0 the fingers close along y, so the yaw is the narrow direction minus 90°.
    return length, width, float(narrow_direction % 180 - 90)


def not_found(label: str, reason: str) -> Thing:
    return Thing(label=label, found=False, reason=reason)


def measure_masks(
    label: str,
    masks: list[Mask],
    frames: dict[str, CameraFrame],
) -> Thing:
    """Back-project every outline pixel with its depth and merge the views into one Thing."""
    points = np.vstack([mask_points(mask, frames[mask.camera]) for mask in masks])
    if len(points) < MIN_MASK_PIXELS:
        return not_found(label, f"too few depth points on {label!r} to measure it")
    # Drop the 2 % stray points at each end (edge pixels that see the table behind the object).
    low, high = np.percentile(points, [2, 98], axis=0)
    points = points[np.all((points >= low - 0.005) & (points <= high + 0.005), axis=1)]
    views = sorted({mask.camera for mask in masks})
    notes = []
    if len(views) == 1:
        notes.append(
            f"seen by {views[0]} only: its far side is hidden, so the centre may lie up to half its depth toward that camera",
        )
    length, width, grip_yaw = footprint(points[:, :2])
    return Thing(
        label=label,
        center_xyz=(points.min(axis=0) + points.max(axis=0)) / 2,
        top=float(points[:, 2].max()),
        size=(length, width, float(np.ptp(points[:, 2]))),
        grip_yaw=grip_yaw,
        on_z=float(points[:, 2].min()),
        views=views,
        masks=list(masks),
        notes=notes,
        id=next(_thing_ids),
    )
