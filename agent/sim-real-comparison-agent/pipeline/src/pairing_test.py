import numpy as np
from pairing import nearest, resample, trajectory_rmse


class TestResample:
    def test_resample_interpolates_evenly(self) -> None:
        t_s = np.array([0.0, 1.0, 2.0])
        values = np.array([[0.0], [10.0], [20.0]])
        assert resample(t_s, values, points=5)[:, 0].tolist() == [
            0.0,
            5.0,
            10.0,
            15.0,
            20.0,
        ]


class TestTrajectoryRmse:
    def test_constant_offset_gives_that_offset(self) -> None:
        a = np.zeros((1, 4, 2))
        b = np.full((2, 4, 2), 3.0)
        b[1] = 0.0
        assert trajectory_rmse(a, b).tolist() == [[3.0, 0.0]]


class TestNearest:
    def test_returns_closest_columns_ranked(self) -> None:
        distances = np.array([[5.0, 1.0, 3.0]])
        assert nearest(distances, 2) == [(0, 1, 1, 1.0), (0, 2, 2, 3.0)]
