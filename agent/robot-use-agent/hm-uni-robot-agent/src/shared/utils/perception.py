import numpy as np
from numpy.typing import NDArray
from scipy import ndimage


def green_mask(rgb: NDArray[np.uint8]) -> NDArray[np.bool_]:
    image = rgb.astype(np.int16)
    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    return (green > 100) & (green - red > 50) & (green - blue > 50)


def white_mask(rgb: NDArray[np.uint8]) -> NDArray[np.bool_]:
    low, high = rgb.min(axis=-1).astype(np.int16), rgb.max(axis=-1).astype(np.int16)
    return (low > 225) & (high - low < 20)


def largest_blob_centroid(mask: NDArray[np.bool_]) -> tuple[int, int]:
    """Return the (row, col) centroid of the largest 4-connected blob in the mask."""
    labels, n_blobs = ndimage.label(mask)
    if n_blobs == 0:
        message = "No pixels matched the mask"
        raise ValueError(message)
    sizes = np.bincount(labels.ravel())[1:]
    rows, cols = np.nonzero(labels == np.argmax(sizes) + 1)
    return round(float(rows.mean())), round(float(cols.mean()))


def pixel_ray_to_plane(
    pixel: tuple[int, int],
    intrinsic_k: NDArray[np.float64],
    t_world_from_optical: NDArray[np.float64],
    plane_z: float,
) -> NDArray[np.float64]:
    """Intersect the camera ray through a (row, col) pixel with the world plane z = plane_z."""
    row, col = pixel
    direction_optical = np.linalg.inv(intrinsic_k) @ np.array([col, row, 1.0])
    origin = t_world_from_optical[:3, 3]
    direction_world = t_world_from_optical[:3, :3] @ direction_optical
    if abs(direction_world[2]) < 1e-9:
        message = "Camera ray is parallel to the plane"
        raise ValueError(message)
    distance = (plane_z - origin[2]) / direction_world[2]
    if distance <= 0:
        message = "Plane is behind the camera"
        raise ValueError(message)
    return origin + distance * direction_world
