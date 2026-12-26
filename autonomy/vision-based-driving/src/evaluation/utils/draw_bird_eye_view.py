from dataclasses import replace

import cv2
import numpy as np
from tracking.types.scene_estimate import SceneEstimate
from tracking.utils.get_lane_point import get_lane_point

PIXELS_PER_METER = 12
CAR_LENGTH_M = 4.5
CAR_HALF_WIDTH_M = 0.95
LANE_HALF_WIDTH_M = 1.75
MARGIN_BEHIND_M = 5.0

BACKGROUND_COLOR = (24, 27, 34)
LINE_POINT_COLOR = (255, 255, 255)
OBSTACLE_POINT_COLOR = (255, 107, 107)
LANE_COLOR = (38, 84, 78)
PATH_COLOR = (64, 224, 196)
CAR_COLOR = (116, 169, 255)


def draw_bird_eye_view(
    line_points: np.ndarray,
    obstacle_points: np.ndarray,
    scene: SceneEstimate,
    size: tuple[int, int],
) -> np.ndarray:
    """Draw what the car believes, from above, with the car at the bottom facing up."""
    width_px, height_px = size
    image = np.full((height_px, width_px, 3), BACKGROUND_COLOR, dtype=np.uint8)

    def convert_to_pixels(points: np.ndarray) -> np.ndarray:
        columns = width_px / 2 - points[:, 1] * PIXELS_PER_METER
        rows = height_px - (points[:, 0] + MARGIN_BEHIND_M) * PIXELS_PER_METER
        return np.stack([columns, rows], axis=-1).round().astype(np.int32)

    distances_m = np.linspace(0, 30, 31)
    center_points = np.array(
        [get_lane_point(scene.lane, distance_m) for distance_m in distances_m],
    )
    headings_rad = scene.lane.heading_rad + scene.lane.curvature_per_m * distances_m
    left_directions = np.stack([-np.sin(headings_rad), np.cos(headings_rad)], axis=-1)
    lane_edges = np.concatenate(
        [
            center_points + LANE_HALF_WIDTH_M * left_directions,
            (center_points - LANE_HALF_WIDTH_M * left_directions)[::-1],
        ],
    )
    cv2.fillPoly(image, [convert_to_pixels(lane_edges)], LANE_COLOR, cv2.LINE_AA)
    cv2.polylines(
        image,
        [convert_to_pixels(center_points)],
        isClosed=False,
        color=PATH_COLOR,
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    for points, color in (
        (line_points, LINE_POINT_COLOR),
        (obstacle_points, OBSTACLE_POINT_COLOR),
    ):
        for point in convert_to_pixels(points):
            cv2.circle(image, point.tolist(), 2, color, cv2.FILLED, cv2.LINE_AA)

    if scene.lead_vehicle is not None:
        # The gap is from bumper to bumper, along the lane
        lead_distance_m = scene.lead_vehicle.gap_m + CAR_LENGTH_M / 2
        corners = np.array(
            [
                get_lane_point(
                    replace(scene.lane, offset_m=scene.lane.offset_m + side_m),
                    distance_m,
                )
                for side_m, distance_m in (
                    (CAR_HALF_WIDTH_M, lead_distance_m),
                    (CAR_HALF_WIDTH_M, lead_distance_m + CAR_LENGTH_M),
                    (-CAR_HALF_WIDTH_M, lead_distance_m + CAR_LENGTH_M),
                    (-CAR_HALF_WIDTH_M, lead_distance_m),
                )
            ],
        )
        cv2.polylines(
            image,
            [convert_to_pixels(corners)],
            isClosed=True,
            color=OBSTACLE_POINT_COLOR,
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    car_corners = np.array(
        [
            [-CAR_LENGTH_M / 2, CAR_HALF_WIDTH_M],
            [CAR_LENGTH_M / 2, -CAR_HALF_WIDTH_M],
        ],
    )
    cv2.rectangle(
        image,
        *convert_to_pixels(car_corners).tolist(),
        CAR_COLOR,
        cv2.FILLED,
    )
    return image
