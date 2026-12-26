import math

import cv2
import numpy as np
from driving.types.drive_frame import DriveFrame
from evaluation.utils.draw_bird_eye_view import draw_bird_eye_view
from perception.types.semantic_class import SemanticClass

CHASE_CAMERA_SIZE = (800, 400)
CAMERA_VIEW_SIZE = (400, 200)
BIRD_EYE_VIEW_SIZE = (400, 600)
TEXT_COLOR = (240, 240, 240)
TEXT_BACKGROUND_COLOR = (24, 27, 34)
TEXT_SCALE = 0.6
CLASS_OVERLAY_COLORS = {
    SemanticClass.ROAD: (60, 110, 200),
    SemanticClass.LANE_LINE: (255, 214, 0),
    SemanticClass.VEHICLE: (255, 70, 70),
}


def draw_drive_frame(frame: DriveFrame) -> np.ndarray:
    """
    Combine all views into one 1200 x 600 image.

    The top left is a view from behind for people, which the car never sees. Below are the
    camera image and the classes that the network found. The right side is the view from above.
    """
    overlay = frame.camera_image.copy()
    for semantic_class, color in CLASS_OVERLAY_COLORS.items():
        is_class = frame.observation.labels == semantic_class
        opacity = 0.35 if semantic_class == SemanticClass.ROAD else 0.8
        overlay[is_class] = (1 - opacity) * overlay[is_class] + opacity * np.array(
            color,
        )

    bird_eye_view = draw_bird_eye_view(
        frame.observation.line_points,
        frame.observation.obstacle_points,
        frame.scene,
        BIRD_EYE_VIEW_SIZE,
    )
    lead_vehicle = frame.scene.lead_vehicle
    status_lines = [
        f"Speed {frame.speed_mps * 3.6:.0f} km/h",
        f"Steering {math.degrees(frame.steering_angle_rad):+.1f} deg",
        f"Acceleration {frame.acceleration_mps2:+.1f} m/s2",
        "Road ahead is free"
        if lead_vehicle is None
        else f"Car ahead {lead_vehicle.gap_m:.0f} m, {lead_vehicle.speed_mps * 3.6:.0f} km/h",
    ]
    for index, status_line in enumerate(status_lines):
        write_text(bird_eye_view, status_line, (12, 54 + 24 * index))

    camera_view = cv2.resize(frame.camera_image, CAMERA_VIEW_SIZE)
    overlay_view = cv2.resize(
        overlay,
        CAMERA_VIEW_SIZE,
        interpolation=cv2.INTER_NEAREST,
    )
    chase_view = frame.chase_image.copy()
    write_text(chase_view, "From behind (only for you)", (12, 26))
    write_text(camera_view, "1. Camera", (12, 26))
    write_text(overlay_view, "2. Perception", (12, 26))
    write_text(bird_eye_view, "3. Tracking and planning", (12, 26))
    left_side = np.vstack([chase_view, np.hstack([camera_view, overlay_view])])
    return np.hstack([left_side, bird_eye_view])


def write_text(image: np.ndarray, text: str, position: tuple[int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width_px, height_px), baseline_px = cv2.getTextSize(text, font, TEXT_SCALE, 1)
    left, bottom = position
    cv2.rectangle(
        image,
        (left - 4, bottom - height_px - 4),
        (left + width_px + 4, bottom + baseline_px),
        TEXT_BACKGROUND_COLOR,
        cv2.FILLED,
    )
    cv2.putText(image, text, position, font, TEXT_SCALE, TEXT_COLOR, 1, cv2.LINE_AA)
