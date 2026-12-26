import numpy as np
from numpy.typing import NDArray
from shared.constants.world import IMAGE_SIZE
from shared.types.vector import Vector


def parse_pixel(values: tuple[int, int]) -> tuple[int, int]:
    x, y = (round(float(value)) for value in values)
    if not (0 <= x < IMAGE_SIZE and 0 <= y < IMAGE_SIZE):
        message = f"pixel {(x, y)} is outside the {IMAGE_SIZE}x{IMAGE_SIZE} picture; pixels are (x, y) = (column, row)"
        raise ValueError(message)
    return x, y


def parse_vector(values: Vector, name: str) -> NDArray[np.float64]:
    vector = np.asarray(values, dtype=float).reshape(-1)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        message = f"{name} must be three finite numbers (x, y, z) in metres"
        raise ValueError(message)
    return vector
