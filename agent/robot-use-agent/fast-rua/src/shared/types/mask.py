from dataclasses import dataclass, field
from itertools import count

import numpy as np
from numpy.typing import NDArray

_mask_ids = count(1)


@dataclass
class Mask:
    camera: str
    label: str
    color: str
    pixels: NDArray[np.bool_] = field(repr=False)
    id: int = field(default_factory=lambda: next(_mask_ids))

    @property
    def area(self) -> int:
        return int(self.pixels.sum())

    def __repr__(self) -> str:
        ys, xs = np.nonzero(self.pixels)
        centroid = (round(xs.mean()), round(ys.mean()))
        box = f"({xs.min()}, {ys.min()})-({xs.max()}, {ys.max()})"
        return f"Mask#{self.id} {self.camera} {self.label!r} score 0.90  centroid {centroid}  box {box}  {self.area} px"
