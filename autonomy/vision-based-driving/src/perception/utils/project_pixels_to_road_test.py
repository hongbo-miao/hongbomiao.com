import numpy as np
import pytest
from perception.utils.project_pixels_to_road import project_pixels_to_road
from simulation.types.camera_config import CameraConfig


class TestProjectPixelsToRoad:
    def test_finds_a_point_from_its_pixel(self) -> None:
        camera_config = CameraConfig()
        distance_m = 20.0
        left_m = 3.0
        focal_length_px = camera_config.focal_length_px
        row = camera_config.horizon_row - 0.5
        row += focal_length_px * camera_config.height_above_road_m / distance_m
        column = (
            camera_config.width_px / 2 - 0.5 - focal_length_px * left_m / distance_m
        )

        points = project_pixels_to_road(
            np.array([row]),
            np.array([column]),
            camera_config,
        )

        assert points[0].tolist() == pytest.approx(
            [distance_m + camera_config.forward_offset_m, left_m],
        )
