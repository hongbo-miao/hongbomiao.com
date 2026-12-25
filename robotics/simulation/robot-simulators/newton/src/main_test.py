import main
import pytest


class TestBuildModel:
    def test_pendulum_starts_at_release_angle(self) -> None:
        _, body, state = main.build_model()

        pendulum = state.body_q.numpy()[body["pendulum"]]
        bob = pendulum[:3] + main.rotate(pendulum[3:], main.BOB_LOCAL)

        assert "box" in body
        assert main.pendulum_angle_from_bob(bob[0], bob[2]) == pytest.approx(
            main.INITIAL_ANGLE,
            abs=1e-3,
        )
