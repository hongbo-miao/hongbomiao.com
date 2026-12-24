import jax.numpy as jnp
import main
import pytest


class TestUpdate:
    def test_learns_linear_function(self) -> None:
        x = jnp.array([-1.0, 0.0, 1.0])
        y = 2 * x - 1
        w, b = jnp.array(0.0), jnp.array(0.0)

        for _ in range(100):
            w, b = main.update(w, b, x, y, 0.1)

        assert w == pytest.approx(2, abs=0.01)
        assert b == pytest.approx(-1, abs=0.01)
