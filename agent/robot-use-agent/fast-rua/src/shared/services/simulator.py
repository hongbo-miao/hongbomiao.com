"""The MuJoCo tabletop: physics, cameras, and the success check the agent never sees."""

from typing import TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Callable

from shared.constants.world import (
    CAMERAS,
    CUBE_COLORS,
    CUBE_HALF_SIZE_M,
    FINGER_JOINTS,
    HAND_JOINTS,
    HOME_POSITION,
    IMAGE_SIZE,
    INSTRUCTION,
    MAX_FINGER_OPENING_M,
    PHYSICS_STEPS_PER_CONTROL_STEP,
    PLATE_HALF_HEIGHT_M,
    PLATE_RADIUS_M,
    ROBOT_BODIES,
    SPAWN_X,
    SPAWN_Y,
    TARGET_OBJECT,
)
from shared.types.camera import Camera
from shared.types.camera_frame import CameraFrame
from shared.types.errors import EpisodeOverError
from shared.utils.build_scene_xml import build_scene_xml


class Simulator:
    def __init__(self, seed: int = 0, max_steps: int = 300) -> None:
        self.model = mujoco.MjModel.from_xml_string(build_scene_xml())
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, IMAGE_SIZE, IMAGE_SIZE)
        self.instruction = INSTRUCTION
        self.max_steps = max_steps
        self.steps = 0
        self.outcome: str | None = None  # "success" or "step_budget_exhausted"
        self.on_step: list[Callable[[], None]] = []
        robot_body_ids = [self.model.body(name).id for name in ROBOT_BODIES]
        self._robot_geom_ids = np.flatnonzero(
            np.isin(self.model.geom_bodyid, robot_body_ids),
        )
        self._reset(seed)

    def _reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        for name, value in zip(HAND_JOINTS, (*HOME_POSITION, 0.0), strict=True):
            self.data.joint(name).qpos[0] = value
        for name in FINGER_JOINTS:
            self.data.joint(name).qpos[0] = MAX_FINGER_OPENING_M
        self.data.ctrl[:] = [
            *HOME_POSITION,
            0.0,
            MAX_FINGER_OPENING_M,
            MAX_FINGER_OPENING_M,
        ]

        # Place the plate and the cubes at random, well apart, on the table.
        placed: list[NDArray[np.float64]] = []
        for name in ["plate", *(f"{color}_cube" for color in CUBE_COLORS)]:
            while True:
                xy = rng.uniform([SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]])
                if all(np.linalg.norm(xy - other) > 0.13 for other in placed):
                    placed.append(xy)
                    break
            if name == "plate":
                self.model.body("plate").pos[:2] = xy
            else:
                yaw = rng.uniform(-np.pi / 4, np.pi / 4)
                quaternion = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
                self.data.joint(name).qpos[:] = [*xy, CUBE_HALF_SIZE_M, *quaternion]
        for _ in range(50):  # let everything settle
            mujoco.mj_step(self.model, self.data)

    # ---- control ----
    @property
    def over(self) -> bool:
        return self.outcome is not None

    @property
    def steps_left(self) -> int:
        return max(0, self.max_steps - self.steps)

    def over_text(self) -> str:
        if self.outcome == "success":
            return "The episode is over: the environment reports SUCCESS: the task is complete."
        return f"The episode is over: the step budget is used up ({self.steps} of {self.max_steps}); the episode is over."

    def set_hand_target(self, position: NDArray[np.float64], yaw: float) -> None:
        self.data.ctrl[0:3] = position
        self.data.ctrl[3] = yaw

    def set_finger_target(self, opening: float) -> None:
        self.data.ctrl[4:6] = np.clip(opening, 0.0, 1.0) * MAX_FINGER_OPENING_M

    def step(self) -> None:
        """Advance one 0.05 s control step and judge the task."""
        if self.over:
            raise EpisodeOverError(self.outcome)
        for _ in range(PHYSICS_STEPS_PER_CONTROL_STEP):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        for callback in self.on_step:
            callback()
        if self._is_success():
            self.outcome = "success"
        elif self.steps >= self.max_steps:
            self.outcome = "step_budget_exhausted"

    # ---- state ----
    @property
    def hand_position(self) -> NDArray[np.float64]:
        return np.array([self.data.joint(name).qpos[0] for name in HAND_JOINTS[:3]])

    @property
    def hand_yaw(self) -> float:
        return float(self.data.joint("hand_yaw").qpos[0])

    @property
    def finger_gap(self) -> float:
        return float(sum(self.data.joint(name).qpos[0] for name in FINGER_JOINTS))

    def _is_success(self) -> bool:
        """Return whether the red cube rests on the plate, let go."""
        cube = self.data.body(TARGET_OBJECT).xpos
        plate = self.data.body("plate").xpos
        on_plate = np.linalg.norm(cube[:2] - plate[:2]) < PLATE_RADIUS_M - 0.01
        resting = abs(cube[2] - (2 * PLATE_HALF_HEIGHT_M + CUBE_HALF_SIZE_M)) < 0.006
        cube_id = self.model.body(TARGET_OBJECT).id
        finger_ids = {self.model.body(name).id for name in FINGER_JOINTS}
        held = any(
            cube_id in bodies and bodies & finger_ids
            for contact in self.data.contact[: self.data.ncon]
            for bodies in [
                {
                    self.model.geom_bodyid[contact.geom1],
                    self.model.geom_bodyid[contact.geom2],
                },
            ]
        )
        return bool(on_plate and resting and not held)

    # ---- cameras ----
    def camera(self, name: str) -> Camera:
        camera_id = self.model.camera(name).id
        focal = IMAGE_SIZE / 2 / np.tan(np.deg2rad(self.model.cam_fovy[camera_id]) / 2)
        intrinsic = np.array(
            [
                [focal, 0.0, IMAGE_SIZE / 2],
                [0.0, focal, IMAGE_SIZE / 2],
                [0.0, 0.0, 1.0],
            ],
        )
        # MuJoCo cameras look along -z with y up; the optical frame looks along +z with y down.
        world_from_optical = np.eye(4)
        rotation = self.data.cam_xmat[camera_id].reshape(3, 3)
        world_from_optical[:3, :3] = rotation @ np.diag([1.0, -1.0, -1.0])
        world_from_optical[:3, 3] = self.data.cam_xpos[camera_id]
        return Camera(intrinsic, world_from_optical)

    def render_rgb(self, camera: str) -> NDArray[np.uint8]:
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def render(self, camera: str) -> CameraFrame:
        if camera not in CAMERAS:
            message = f"unknown camera {camera!r}: the cameras are {', '.join(CAMERAS)}"
            raise ValueError(message)
        rgb = self.render_rgb(camera)
        self.renderer.enable_depth_rendering()
        depth = self.render_rgb(camera).astype(np.float32)
        self.renderer.disable_depth_rendering()
        # Segmentation only removes the robot's own pixels, which a real robot knows too.
        self.renderer.enable_segmentation_rendering()
        geom_ids = self.render_rgb(camera)[..., 0]
        self.renderer.disable_segmentation_rendering()
        return CameraFrame(
            rgb,
            depth,
            np.isin(geom_ids, self._robot_geom_ids),
            self.camera(camera),
        )

    def close(self) -> None:
        self.renderer.close()
