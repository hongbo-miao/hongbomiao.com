from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from shared.constants.robot import YAW_TOLERANCE_DEG
from shared.constants.world import HOME_POSITION
from shared.utils.format_text import angles_text, gripper_text, wrap_degrees, xyz_text


@dataclass
class Move:
    at: NDArray[np.float64]
    yaw: float
    target: NDArray[np.float64]
    target_yaw: float
    steps: int
    steps_left: int
    reached: bool
    blocked: bool
    kind: str = "Move"
    notes: list[str] = field(default_factory=list)
    dry_run_reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.reached and not self.blocked

    def __repr__(self) -> str:
        error_mm = float(np.linalg.norm(self.at - self.target)) * 1000
        error_deg = abs(wrap_degrees(self.yaw - self.target_yaw))
        at = f"{xyz_text(self.at)} {angles_text(self.yaw)}"
        cost = f"{self.steps} steps  [{self.steps_left} steps left]"
        notes = "".join(f"\n  note: {note}" for note in self.notes)
        target = f"{xyz_text(self.target)} {angles_text(self.target_yaw)}"
        if self.kind == "Move (dry run)":
            verdict = (
                "reachable" if self.reached else f"NOT reachable: {self.dry_run_reason}"
            )
            return f"{self.kind}: {verdict}  target {target}{notes}"
        if self.ok:
            return f"{self.kind}: at {at}  ±{error_mm:.0f} mm {error_deg:.0f}°  {cost}{notes}"
        problem = "BLOCKED" if self.blocked else "short of target"
        return f"{self.kind}: {problem} - at {at}, {error_mm:.0f} mm / {error_deg:.0f}° from {target}  {cost}{notes}"


@dataclass
class Grip:
    holding: bool
    width_m: float
    opening: float
    steps: int
    steps_left: int

    def __repr__(self) -> str:
        what = (
            f"closed on something ~{self.width_m * 100:.1f} cm wide (holding)"
            if self.holding
            else gripper_text(self.width_m, self.opening, show_gap=True)
        )
        return f"Grip: {what}  {self.steps} steps  [{self.steps_left} steps left]"


@dataclass
class State:
    at: NDArray[np.float64]
    yaw: float
    gripper: float
    width_m: float
    holding: bool
    steps_used: int
    max_steps: int

    def __repr__(self) -> str:
        gripper = (
            f"holding something ~{self.width_m * 100:.1f} cm wide"
            if self.holding
            else gripper_text(self.width_m, self.gripper, show_gap=False)
        )
        distance = float(np.linalg.norm(self.at - HOME_POSITION))
        turned = abs(wrap_degrees(self.yaw))
        home = (
            "(home)"
            if distance < 0.005 and turned < YAW_TOLERANCE_DEG
            else f"({distance * 100:.0f} cm / {turned:.0f}° from home)"
        )
        return (
            f"step {self.steps_used} of {self.max_steps} ({self.max_steps - self.steps_used} left)\n"
            f"arm: grasp point {xyz_text(self.at)} {angles_text(self.yaw)}  gripper {gripper}  {home}"
        )


@dataclass
class Spot:
    """A 3-D point that unpacks like a tuple: `x, y, z = spot`."""

    xyz: NDArray[np.float64]
    description: str

    def __iter__(self):  # noqa: ANN204
        return iter(float(value) for value in self.xyz)

    def __getitem__(self, index: int) -> float:
        return float(self.xyz[index])

    def __repr__(self) -> str:
        return f"Spot {xyz_text(self.xyz)} {self.description}"


@dataclass
class Picture:
    attached: list[tuple[str, Image.Image]]
    text: str

    def __repr__(self) -> str:
        return self.text
