import numpy as np

RESAMPLE_POINTS = 64


def resample(
    t_s: np.ndarray,
    values: np.ndarray,
    points: int = RESAMPLE_POINTS,
) -> np.ndarray:
    """Resample a (frames, signals) array onto `points` evenly spaced times over the episode."""
    target = np.linspace(t_s[0], t_s[-1], points)
    return np.stack(
        [
            np.interp(target, t_s, values[:, column])
            for column in range(values.shape[1])
        ],
        axis=1,
    )


def trajectory_rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """RMS distance between each trajectory in `a` (n, points, signals) and each in `b`."""
    difference = a[:, None, :, :] - b[None, :, :, :]
    return np.sqrt(np.mean(difference**2, axis=(2, 3)))


def nearest(
    distances: np.ndarray,
    count: int,
) -> list[tuple[int, int, int, float]]:
    """Return (row, column, rank, distance) for the `count` closest columns of each row."""
    pairs: list[tuple[int, int, int, float]] = []
    for row in range(distances.shape[0]):
        order = np.argsort(distances[row], kind="stable")[:count]
        pairs.extend(
            (row, int(column), rank, float(distances[row, column]))
            for rank, column in enumerate(order, start=1)
        )
    return pairs
