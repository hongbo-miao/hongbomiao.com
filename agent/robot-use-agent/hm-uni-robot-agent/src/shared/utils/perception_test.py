import numpy as np
import pytest
from shared.utils.perception import (
    green_mask,
    largest_blob_centroid,
    pixel_ray_to_plane,
    white_mask,
)


def make_image() -> np.ndarray:
    image = np.full((40, 40, 3), (200, 160, 110), dtype=np.uint8)
    image[5:9, 5:9] = (40, 180, 60)
    image[20:30, 10:20] = (40, 180, 60)
    image[30:34, 30:34] = (230, 30, 30)
    image[0:6, 30:40] = (245, 245, 245)
    return image


class TestMasks:
    def test_green_mask_finds_green_pixels(self) -> None:
        mask = green_mask(make_image())
        assert mask.sum() == 4 * 4 + 10 * 10

    def test_white_mask_ignores_table(self) -> None:
        mask = white_mask(make_image())
        assert mask.sum() == 6 * 10


class TestLargestBlobCentroid:
    def test_returns_centroid_of_largest_blob(self) -> None:
        assert largest_blob_centroid(green_mask(make_image())) == (24, 14)

    def test_raises_on_empty_mask(self) -> None:
        with pytest.raises(ValueError, match="No pixels"):
            largest_blob_centroid(np.zeros((5, 5), dtype=bool))


class TestPixelRayToPlane:
    # A camera 1 m above the origin looking straight down: optical z -> world -z.
    intrinsic_k = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    t_world_from_optical = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )

    def test_principal_point_hits_below_camera(self) -> None:
        point = pixel_ray_to_plane(
            (50, 50),
            self.intrinsic_k,
            self.t_world_from_optical,
            0.0,
        )
        np.testing.assert_allclose(point, [0.0, 0.0, 0.0], atol=1e-12)

    def test_offset_pixel_scales_with_depth(self) -> None:
        point = pixel_ray_to_plane(
            (50, 60),
            self.intrinsic_k,
            self.t_world_from_optical,
            0.5,
        )
        np.testing.assert_allclose(point, [0.05, 0.0, 0.5], atol=1e-12)

    def test_raises_when_plane_is_behind_camera(self) -> None:
        with pytest.raises(ValueError, match="behind"):
            pixel_ray_to_plane(
                (50, 50),
                self.intrinsic_k,
                self.t_world_from_optical,
                2.0,
            )
