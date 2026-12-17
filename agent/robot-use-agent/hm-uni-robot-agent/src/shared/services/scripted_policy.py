"""A scripted RGB-only pick-and-place: find the cube and plate by color, then move, grasp and release."""

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from shared.constants.scene import (
    APPROACH_HEIGHT_M,
    ARM,
    CUBE_HALF_HEIGHT_M,
    PLATE_SURFACE_Z_M,
)
from shared.types.camera_view import CameraView
from shared.utils.call_tool import call_tool
from shared.utils.perception import (
    green_mask,
    largest_blob_centroid,
    pixel_ray_to_plane,
    white_mask,
)
from uni_robot_agent import Session, ToolOutput

logger = logging.getLogger(__name__)


def capture(session: Session, cameras: list[str]) -> tuple[str, dict[str, CameraView]]:
    output = call_tool(session, "capture_scene", {"cameras": cameras})
    calibration = output.extra["camera_calibration"]
    views = {}
    for camera in cameras:
        info = calibration[camera]
        views[camera] = CameraView(
            rgb=np.asarray(Image.open(info["image_path"]).convert("RGB")),
            intrinsic_k=np.asarray(info["intrinsic_K"], dtype=float),
            t_world_from_optical=np.asarray(info["T_world_from_optical"], dtype=float),
        )
    return output.extra["snapshot_id"], views


def locate_cube(
    session: Session,
    snapshot_id: str,
    views: dict[str, CameraView],
) -> NDArray[np.float64]:
    """Triangulate the green cube from its pixel centroid in two calibrated RGB views."""
    observations = [
        {"camera": camera, "pixel": list(largest_blob_centroid(green_mask(view.rgb)))}
        for camera, view in views.items()
    ]
    arguments = {
        "method": "triangulate",
        "snapshot_id": snapshot_id,
        "observations": observations,
    }
    output = call_tool(session, "locate", arguments)
    geometry = output.extra["geometry"]
    if not geometry["valid"]:
        message = f"Triangulation rejected: {geometry['reasons']}"
        raise RuntimeError(message)
    position = np.asarray(geometry["point_xyz"], dtype=float)
    logger.info(f"Triangulated green cube at {np.round(position, 3).tolist()}")
    return position


def locate_plate(view: CameraView) -> NDArray[np.float64]:
    """Project the white plate centroid in the front view onto the table plane."""
    pixel = largest_blob_centroid(white_mask(view.rgb))
    position = pixel_ray_to_plane(
        pixel,
        view.intrinsic_k,
        view.t_world_from_optical,
        PLATE_SURFACE_Z_M,
    )
    logger.info(f"Projected plate at {np.round(position, 3).tolist()}")
    return position


def move(
    session: Session,
    position: NDArray[np.float64],
    gripper: float | None = None,
    profile: str = "standard",
) -> ToolOutput:
    target: dict[str, Any] = {
        "arm": ARM,
        "pose": [*map(float, position), 0.0, 0.0, 0.0],
    }
    if gripper is not None:
        target["gripper"] = gripper
    output = call_tool(session, "move", {"profile": profile, "targets": [target]})
    feedback = output.extra.get("feedback", {})
    logger.info(
        f"move -> {np.round(position, 3).tolist()} "
        f"reached={feedback.get('pose_reached')} steps={feedback.get('steps_executed')}",
    )
    return output


def run_pick_and_place(session: Session) -> None:
    snapshot_id, views = capture(session, ["front", "top"])
    cube = locate_cube(session, snapshot_id, views)
    plate = locate_plate(views["front"])

    grasp_z = max(cube[2], CUBE_HALF_HEIGHT_M)
    above_cube = np.array([cube[0], cube[1], APPROACH_HEIGHT_M])
    above_plate = np.array([plate[0], plate[1], APPROACH_HEIGHT_M])
    place = np.array(
        [plate[0], plate[1], PLATE_SURFACE_Z_M + CUBE_HALF_HEIGHT_M + 0.01],
    )

    move(session, above_cube, gripper=1.0, profile="approach")
    move(session, np.array([cube[0], cube[1], grasp_z]), profile="precision")
    call_tool(session, "grasp", {"targets": [{"arm": ARM}], "steps": 12})
    move(session, above_cube)
    move(session, above_plate)
    move(session, place, profile="precision")
    call_tool(session, "release", {"targets": [{"arm": ARM}], "steps": 12})
    move(session, above_plate)
    call_tool(session, "hold", {"steps": 20})

    summary = "Placed the green cube on the plate using RGB triangulation."
    call_tool(session, "finish", {"status": "success", "summary": summary})
