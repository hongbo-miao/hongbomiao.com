from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Camera:
    """Pinhole camera. Pixels are (x, y); the optical frame is x right, y down, z forward."""

    intrinsic: NDArray[np.float64]
    world_from_optical: NDArray[np.float64]

    def pixel_ray(
        self,
        pixel: tuple[float, float],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        direction = (
            self.world_from_optical[:3, :3]
            @ np.linalg.inv(self.intrinsic)
            @ [*pixel, 1.0]
        )
        return self.world_from_optical[:3, 3], direction / np.linalg.norm(direction)

    def backproject(
        self,
        pixels_xy: NDArray[np.float64],
        depths: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """World points of (N, 2) pixels whose depths are distances along the optical axis."""
        homogeneous = np.hstack([pixels_xy, np.ones((len(pixels_xy), 1))])
        optical = (np.linalg.inv(self.intrinsic) @ homogeneous.T).T * depths[:, None]
        rotation, translation = (
            self.world_from_optical[:3, :3],
            self.world_from_optical[:3, 3],
        )
        return optical @ rotation.T + translation

    def project(self, point: NDArray[np.float64]) -> tuple[float, float] | None:
        """Pixel where a world point appears, or None when it is behind the camera."""
        optical = np.linalg.inv(self.world_from_optical) @ [*point, 1.0]
        if optical[2] <= 1e-6:
            return None
        pixel = self.intrinsic @ (optical[:3] / optical[2])
        return float(pixel[0]), float(pixel[1])
