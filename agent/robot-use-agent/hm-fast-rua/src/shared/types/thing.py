import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from shared.types.errors import NotFoundError
from shared.types.mask import Mask


@dataclass
class Thing:
    label: str
    found: bool = True
    reason: str = ""
    center_xyz: NDArray[np.float64] | None = None
    top: float = math.nan
    size: tuple[float, float, float] = (math.nan, math.nan, math.nan)
    grip_yaw: float | None = None
    on_z: float = math.nan
    views: list[str] = field(default_factory=list)
    masks: list[Mask] = field(default_factory=list, repr=False)
    notes: list[str] = field(default_factory=list)
    id: int | None = None

    @property
    def center(self) -> NDArray[np.float64]:
        if not self.found or self.center_xyz is None:
            message = f"{self.label!r} was NOT FOUND: {self.reason}"
            raise NotFoundError(message)
        return self.center_xyz

    def __repr__(self) -> str:
        notes = "".join(f"\n  note: {note}" for note in self.notes)
        if not self.found:
            return f"Thing {self.label!r}  NOT FOUND: {self.reason}{notes}"
        cx, cy, cz = self.center
        length, width, height = self.size
        shape = (
            "round  grip_yaw any"
            if self.grip_yaw is None
            else f"grip_yaw {self.grip_yaw:.0f}°"
        )
        views = f"{len(self.views)} view{'s' * (len(self.views) != 1)} ({', '.join(self.views)})"
        return (
            f"Thing#{self.id} {self.label!r}  center ({cx:.3f}, {cy:.3f}, {cz:.3f})  top {self.top:.3f}  "
            f"size {length:.3f}\u00d7{width:.3f}\u00d7{height:.3f} {shape}  on z {self.on_z:.3f}  {views}{notes}"
        )
