from typing import Any

import gymnasium as gym
import numpy as np


class MarioProgressWrapper(gym.Wrapper[np.ndarray, int, np.ndarray, int]):
    """Shrink the reward and keep only the info that training needs."""

    # Large rewards make the critic's gradient drown out the actor's in the shared network
    REWARD_SCALE = 100.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        return observation, self._select_info(info)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, is_terminated, is_truncated, info = self.env.step(action)
        return (
            observation,
            float(reward) / self.REWARD_SCALE,
            is_terminated,
            is_truncated,
            self._select_info(info),
        )

    @staticmethod
    def _select_info(info: dict[str, Any]) -> dict[str, Any]:
        return {
            "distance": int(info["x_pos_max"]),
            "is_cleared": bool(info["flag_get"]),
        }
