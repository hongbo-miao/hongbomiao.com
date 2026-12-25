import benchmark
import main
import numpy as np
import pytest


class TestRotate:
    def test_pendulum_angle_matches_hinge_rotation(self) -> None:
        half_angle = main.INITIAL_ANGLE / 2
        hinge_rotation = np.array([np.cos(half_angle), 0.0, np.sin(half_angle), 0.0])

        bob = main.rotate(hinge_rotation, main.BOB_LOCAL)

        assert main.pendulum_angle_from_bob(
            bob[0],
            benchmark.PIVOT_Z + bob[2],
        ) == pytest.approx(main.INITIAL_ANGLE)
