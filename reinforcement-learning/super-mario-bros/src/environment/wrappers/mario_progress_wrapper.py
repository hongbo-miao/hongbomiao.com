from typing import Any

import gymnasium as gym
import numpy as np


class MarioProgressWrapper(gym.Wrapper[np.ndarray, int, np.ndarray, int]):
    """Scale the reward to [-1, 1] and keep only the info that training needs."""

    REWARD_SCALE = 15.0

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
