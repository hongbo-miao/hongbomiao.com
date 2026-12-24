import jax.numpy as jnp
import main
from jax.random import PRNGKey


class TestTrainStep:
    def test_reduces_loss(self) -> None:
        state = main.create_train_state(PRNGKey(0), learning_rate=1e-3)
        batch = {
            "image": jnp.ones((2, 28, 28, 1)),
            "label": jnp.array([3, 3]),
        }

        state, first_loss = main.train_step(state, batch)
        _, second_loss = main.train_step(state, batch)

        assert second_loss < first_loss
