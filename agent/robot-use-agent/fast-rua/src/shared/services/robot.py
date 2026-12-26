"""
The `robot` object the model's cells use (section 3 of Fast-RUA's LIBERO prompt).

Every result prints in the format Fast-RUA's model was trained on. The hand always points
straight down, so pitch stays 90. Left out: arc, to_pixel, image, depth, camera,
find(at=/points=/box=), look(crop=/zoom=) and to_world(pair=).
"""

import math

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from shared.constants.robot import (
    BLOCKED_LAG_M,
    HOLDING_MIN_GAP_M,
    LIFT_BEFORE_HOME_Z,
    MAX_SETTLE_STEPS,
    MAX_SPEED_M_S,
    MAX_YAW_RATE_DEG_S,
    MOVED_OBJECT_DISTANCE_M,
    POSITION_TOLERANCE_M,
    PRESSING_ERROR_M,
    SAME_OBJECT_DISTANCE_M,
    YAW_TOLERANCE_DEG,
)
from shared.constants.world import (
    CAMERAS,
    CONTROL_STEP_S,
    HOME_POSITION,
    IMAGE_SIZE,
    MAX_FINGER_OPENING_M,
)
from shared.services.simulator import Simulator
from shared.types.camera_frame import CameraFrame
from shared.types.errors import EpisodeOverError, NotExecutedError, RobotError
from shared.types.mask import Mask
from shared.types.robot_results import Grip, Move, Picture, Spot, State
from shared.types.thing import Thing
from shared.types.vector import Vector
from shared.utils.draw_overlays import draw_overlays
from shared.utils.find_masks import find_masks, mask_center
from shared.utils.format_text import angles_text, wrap_degrees, xyz_text
from shared.utils.get_unreachable_reason import get_unreachable_reason
from shared.utils.measure_masks import measure_masks, not_found
from shared.utils.parse_arguments import parse_pixel, parse_vector

type Target = str | Mask | list[Mask] | Thing | tuple[str, tuple[int, int]]
type Outlines = tuple[str, list[Mask], list[str]]


class Robot:
    def __init__(self, simulator: Simulator) -> None:
        self._sim = simulator
        self._yaw_target_deg = 0.0
        self._finger_target = 1.0
        self._things: dict[str, Thing] = {}
        self.pictures: list[Picture] = []  # attached by look() during the current cell

    # ---- reading ----
    @property
    def task(self) -> str:
        sim = self._sim
        return (
            f"Task: {sim.instruction}\n"
            f"Budget: {sim.max_steps} steps; used {sim.steps}, {sim.steps_left} left\n"
            f"Start pose of the arm: grasp point {xyz_text(HOME_POSITION)} {angles_text(0.0)}"
        )

    @property
    def things(self) -> list[Thing]:
        return list(self._things.values())

    def state(self) -> State:
        sim = self._sim
        return State(
            at=sim.hand_position,
            yaw=math.degrees(sim.hand_yaw),
            gripper=sim.finger_gap / (2 * MAX_FINGER_OPENING_M),
            width_m=sim.finger_gap,
            holding=self._is_holding(),
            steps_used=sim.steps,
            max_steps=sim.max_steps,
        )

    # ---- motion ----
    def goto(
        self,
        xyz: Vector | None = None,
        *,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        grip: str | float | None = None,
        by: Vector | None = None,
        speed: float = MAX_SPEED_M_S,
        dry_run: bool = False,
    ) -> Move:
        """Move the grasp point in a straight line to `xyz`, or by `by`, turning the hand on the way."""
        start = self._sim.hand_position
        target = start.copy() if xyz is None else parse_vector(xyz, "xyz")
        if by is not None:
            target = target + parse_vector(by, "by")
        if pitch is not None and abs(pitch - 90.0) > 10.0:
            message = f"Move: NOT executed - this hand only points straight down: ask for pitch 90, not {pitch:.0f}"
            raise NotExecutedError(message)
        target_yaw = self._nearest_heading(
            (self._yaw_target_deg if yaw is None else yaw) - (roll or 0.0),
        )
        if not 0.01 <= speed <= MAX_SPEED_M_S:
            message = f"speed must be 0.01..{MAX_SPEED_M_S} m/s"
            raise ValueError(message)
        reason = get_unreachable_reason(start, target)
        if dry_run:
            return Move(
                at=start,
                yaw=math.degrees(self._sim.hand_yaw),
                target=target,
                target_yaw=target_yaw,
                steps=0,
                steps_left=self._sim.steps_left,
                reached=reason is None,
                blocked=False,
                kind="Move (dry run)",
                dry_run_reason=reason,
            )
        if reason:
            message = f"Move: NOT executed - {reason}"
            raise NotExecutedError(message)
        was_holding = self._is_holding()  # before a new grip target changes the answer
        if grip is not None:
            self._set_gripper(grip)
        # Go no faster than `speed`, and turn no faster than the yaw rate.
        yaw_rate = MAX_YAW_RATE_DEG_S * speed / MAX_SPEED_M_S
        n_steps = max(
            1,
            math.ceil(np.linalg.norm(target - start) / (speed * CONTROL_STEP_S)),
            math.ceil(
                abs(target_yaw - self._yaw_target_deg) / (yaw_rate * CONTROL_STEP_S),
            ),
        )
        return self._run_path(start, target, target_yaw, n_steps, was_holding)

    def gripper(self, opening: str | float) -> Grip:
        """Open or close ('open', 'close' or 0..1) and wait until the fingers stop."""
        self._set_gripper(opening)
        steps = 0
        previous_gap = self._sim.finger_gap
        for i in range(25):
            steps += self._step()
            gap = self._sim.finger_gap
            if i >= 4 and abs(gap - previous_gap) < 0.0002:
                break
            previous_gap = gap
        gap = self._sim.finger_gap
        return Grip(
            self._is_holding(),
            gap,
            gap / (2 * MAX_FINGER_OPENING_M),
            steps,
            self._sim.steps_left,
        )

    def home(self) -> Move:
        """Lift if low, then return to the start pose."""
        steps = 0
        x, y, z = self._sim.hand_position
        if z < LIFT_BEFORE_HOME_Z:
            steps = self.goto((x, y, LIFT_BEFORE_HOME_Z)).steps
        move = self.goto(HOME_POSITION, pitch=90, yaw=0)
        move.kind = "Homing"
        move.steps += steps
        return move

    def wait(self, n: int) -> str:
        if not 1 <= n <= 400:
            message = "wait takes 1..400 steps"
            raise ValueError(message)
        for _ in range(n):
            self._step()
        return f"Waited {n} steps ({n * CONTROL_STEP_S:.2f} s)  [{self._sim.steps_left} steps left]"

    # ---- seeing ----
    def look(
        self,
        cams: str | list[str] = "all",
        *,
        grid: bool = False,
        marks: list[tuple] | None = None,
        masks: list[Mask] | None = None,
        tile: bool = False,
    ) -> Picture:
        """Attach pictures to the cell's result, with a grid, marks or outlines drawn on them."""
        if cams == "all":
            names = list(CAMERAS)
        else:
            names = [cams] if isinstance(cams, str) else list(cams)
        flags = [
            flag
            for flag, used in (("grid", grid), ("outlines", masks), ("marks", marks))
            if used
        ]
        images = []
        for name in names:
            frame = self._frame(name)
            image = Image.fromarray(frame.rgb)
            own_masks = [mask for mask in masks or [] if mask.camera == name]
            draw_overlays(image, frame, own_masks, marks or [], grid)
            images.append(image)
        if tile and len(images) > 1:
            joined = ", ".join(names)
            canvas = Image.new(
                "RGB",
                (sum(image.width + 4 for image in images) - 4, IMAGE_SIZE),
            )
            for index, image in enumerate(images):
                canvas.paste(image, (index * (IMAGE_SIZE + 4), 0))
            caption = f"look: {joined} ({', '.join([*flags, 'side by side'])})"
            picture = Picture(
                [(caption, canvas)],
                f"[picture attached: {joined}, side by side]",
            )
        else:
            detail = f" ({', '.join(flags)})" if flags else ""
            picture = Picture(
                [
                    (f"look: {name}{detail}", image)
                    for name, image in zip(names, images, strict=True)
                ],
                "\n".join(f"[picture attached: {name}{detail}]" for name in names),
            )
        print(picture.text)  # noqa: T201 - the cell's output is what the model reads
        self.pictures.append(picture)
        return picture

    def find(self, cam: str, words: str) -> list[Mask]:
        return find_masks(cam, self._frame(cam), words)

    def measure(self, target: Target) -> Thing:
        """Measure an object's 3-D position, top, size and grip yaw from the depth pictures."""
        frames = {name: self._frame(name) for name in CAMERAS}
        found = self._outlines_for(target, frames)
        if isinstance(found, Thing):
            return found  # NOT FOUND
        label, masks, notes = found
        thing = measure_masks(label, masks, frames)
        thing.notes = notes + thing.notes
        if thing.found:
            self._things[label] = thing
        return thing

    def to_world(
        self,
        cam: str,
        pixel: tuple[int, int],
        *,
        z: float | None = None,
    ) -> Spot:
        """Return the point seen at a pixel, from depth, or where its ray meets the plane `z`."""
        frame = self._frame(cam)
        x, y = parse_pixel(pixel)
        origin, direction = frame.camera.pixel_ray((x, y))
        if z is None:
            depth = np.array([float(frame.depth[y, x])])
            point = frame.camera.backproject(np.array([[x, y]], dtype=float), depth)[0]
            source = "on the depth picture"
        else:
            distance = (
                (z - origin[2]) / direction[2] if abs(direction[2]) > 1e-9 else -1.0
            )
            if distance <= 0:
                message = (
                    "that pixel's ray never meets the plane in front of the camera"
                )
                raise RobotError(message)
            point = origin + distance * direction
            source = f"on plane z {z:.3f}"
        mm_per_px = np.linalg.norm(point - origin) / frame.camera.intrinsic[0, 0] * 1000
        return Spot(
            point,
            f"from {cam} ({x}, {y}) {source}  (~{mm_per_px:.1f} mm per pixel)",
        )

    # ---- internals ----
    def _run_path(
        self,
        start: NDArray[np.float64],
        target: NDArray[np.float64],
        end_yaw: float,
        n_steps: int,
        was_holding: bool,
    ) -> Move:
        """Step the target along the line, then settle; BLOCKED if the hand lags or stops short."""
        sim = self._sim
        start_yaw = self._yaw_target_deg
        self._yaw_target_deg = end_yaw
        steps = 0
        blocked = False
        for fraction in np.linspace(0.0, 1.0, n_steps + 1)[1:]:
            waypoint = start + fraction * (target - start)
            sim.set_hand_target(
                waypoint,
                math.radians(start_yaw + fraction * (end_yaw - start_yaw)),
            )
            steps += self._step()
            if np.linalg.norm(sim.hand_position - waypoint) > BLOCKED_LAG_M:
                blocked = True
                break
        if not blocked:
            for _ in range(MAX_SETTLE_STEPS):
                if self._arrived(target, end_yaw):
                    break
                steps += self._step()
            blocked = np.linalg.norm(sim.hand_position - target) > PRESSING_ERROR_M
        notes = []
        if blocked:
            sim.set_hand_target(sim.hand_position, sim.hand_yaw)  # stop pushing
            notes.append(
                "the hand stopped behind its plan: it is pressing on something - look before going on",
            )
        if was_holding and not self._is_holding():
            notes.append(
                "the fingers closed fully: what they held slipped out - look where it went",
            )
        return Move(
            at=sim.hand_position,
            yaw=math.degrees(sim.hand_yaw),
            target=target,
            target_yaw=end_yaw,
            steps=steps,
            steps_left=sim.steps_left,
            reached=self._arrived(target, end_yaw),
            blocked=bool(blocked),
            notes=notes,
        )

    def _outlines_for(
        self,
        target: Target,
        frames: dict[str, CameraFrame],
    ) -> Outlines | Thing:
        """Return the target's label, its outline in each camera that sees it, and notes; or NOT FOUND."""
        if isinstance(target, str):
            candidates = [
                mask
                for name in CAMERAS
                for mask in find_masks(name, frames[name], target)
            ]
            if not candidates:
                return not_found(
                    target,
                    f"no {target!r} outlined in {', '.join(CAMERAS)}",
                )
            best = max(candidates, key=lambda mask: (mask.camera == "wrist", mask.area))
            notes = self._other_matches(target, candidates, frames)
            return target, self._same_object(best, frames), notes
        if isinstance(target, Mask):
            return target.label, self._same_object(target, frames), []
        if isinstance(target, Thing):
            return self._outlines_near(target, frames)
        if isinstance(target, tuple) and len(target) == 2 and target[0] in CAMERAS:
            return self._outlines_at(target[0], parse_pixel(target[1]), frames)
        if (
            isinstance(target, list)
            and target
            and all(isinstance(mask, Mask) for mask in target)
        ):
            return target[0].label, target, []
        message = (
            "measure takes words, a Mask, (cam, (x, y)), a list of Masks or a Thing"
        )
        raise ValueError(message)

    def _outlines_near(
        self,
        thing: Thing,
        frames: dict[str, CameraFrame],
    ) -> Outlines | Thing:
        if thing.center_xyz is None or not thing.masks:
            return not_found(thing.label, "it was never found")
        color = thing.masks[0].color
        masks = self._masks_near(
            color,
            thing.label,
            thing.center_xyz,
            MOVED_OBJECT_DISTANCE_M,
            frames,
            CAMERAS,
        )
        if not masks:
            reason = "nothing like it near where it was: it may have moved or be hidden by the arm"
            return not_found(thing.label, reason)
        return thing.label, masks, []

    def _outlines_at(
        self,
        cam: str,
        pixel: tuple[int, int],
        frames: dict[str, CameraFrame],
    ) -> Outlines | Thing:
        x, y = pixel
        label = f"at {(x, y)}"
        under = [
            mask
            for color in ("red", "green", "blue", "white")
            for mask in find_masks(cam, frames[cam], color)
            if mask.pixels[y, x]
        ]
        if not under:
            return not_found(label, f"nothing outlined at {(x, y)} in {cam}")
        under[0].label = label
        return label, self._same_object(under[0], frames), []

    def _nearest_heading(self, heading: float) -> float:
        """Return the heading equal to `heading` (±360°) nearest the current one, within the wrist's ±185°."""
        candidates = [
            heading + turns * 360.0
            for turns in (-1, 0, 1)
            if -185.0 <= heading + turns * 360.0 <= 185.0
        ]
        return min(
            candidates or [wrap_degrees(heading)],
            key=lambda value: abs(value - self._yaw_target_deg),
        )

    def _frame(self, cam: str) -> CameraFrame:
        return self._sim.render(cam)

    def _step(self) -> int:
        self._sim.step()
        if self._sim.over:
            raise EpisodeOverError(self._sim.outcome)
        return 1

    def _set_gripper(self, opening: str | float) -> None:
        value = (
            {"open": 1.0, "close": 0.0}.get(opening, opening)
            if isinstance(opening, str)
            else opening
        )
        if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            message = "the gripper takes 'open', 'close' or a number 0..1"
            raise ValueError(message)
        self._finger_target = float(value)
        self._sim.set_finger_target(self._finger_target)

    def _is_holding(self) -> bool:
        """Return whether the fingers stopped wider than asked, on something."""
        gap = self._sim.finger_gap
        return (
            gap > HOLDING_MIN_GAP_M
            and gap > self._finger_target * 2 * MAX_FINGER_OPENING_M + 0.003
        )

    def _arrived(self, target: NDArray[np.float64], yaw_deg: float) -> bool:
        close = np.linalg.norm(self._sim.hand_position - target) < POSITION_TOLERANCE_M
        turned = (
            abs(wrap_degrees(math.degrees(self._sim.hand_yaw) - yaw_deg))
            < YAW_TOLERANCE_DEG
        )
        return bool(close and turned)

    def _masks_near(
        self,
        color: str,
        label: str,
        center: NDArray[np.float64],
        max_distance: float,
        frames: dict[str, CameraFrame],
        cameras: tuple[str, ...] | list[str],
    ) -> list[Mask]:
        """Return, in each camera, the outline of that color whose centre is horizontally nearest `center`."""
        found = []
        for name in cameras:
            masks = find_masks(name, frames[name], color)
            if not masks:
                continue
            distances = [
                float(np.linalg.norm(mask_center(mask, frames)[:2] - center[:2]))
                for mask in masks
            ]
            nearest = int(np.argmin(distances))
            if distances[nearest] < max_distance:
                masks[nearest].label = label
                found.append(masks[nearest])
        return found

    def _same_object(self, mask: Mask, frames: dict[str, CameraFrame]) -> list[Mask]:
        """Return the mask plus the same object's outline in the other cameras, matched in 3-D."""
        others = [name for name in CAMERAS if name != mask.camera]
        center = mask_center(mask, frames)
        return [
            mask,
            *self._masks_near(
                mask.color,
                mask.label,
                center,
                SAME_OBJECT_DISTANCE_M,
                frames,
                others,
            ),
        ]

    def _other_matches(
        self,
        words: str,
        candidates: list[Mask],
        frames: dict[str, CameraFrame],
    ) -> list[str]:
        """Note other objects the words also describe, so the model can choose."""
        seen: list[NDArray[np.float64]] = []
        notes = []
        for mask in sorted(
            candidates,
            key=lambda mask: (mask.camera != "wrist", -mask.area),
        ):
            center = mask_center(mask, frames)
            if all(
                np.linalg.norm(center[:2] - other[:2]) > SAME_OBJECT_DISTANCE_M
                for other in seen
            ):
                if seen:
                    notes.append(
                        f"other {words!r} seen: at ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})",
                    )
                seen.append(center)
        return notes
