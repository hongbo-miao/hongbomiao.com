import math

import main
import pytest


class TestPendulumAngle:
    def test_release_position_matches_initial_angle(self) -> None:
        bob_x = -main.ARM_LENGTH * math.sin(main.INITIAL_ANGLE)
        bob_z = main.PIVOT_Z - main.ARM_LENGTH * math.cos(main.INITIAL_ANGLE)

        assert main.pendulum_angle_from_bob(bob_x, bob_z) == pytest.approx(
            main.INITIAL_ANGLE,
        )
