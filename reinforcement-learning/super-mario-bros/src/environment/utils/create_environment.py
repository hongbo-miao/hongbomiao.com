import gym_super_mario_bros
import gymnasium as gym
from environment.wrappers.mario_progress_wrapper import MarioProgressWrapper
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.wrappers import (
    FrameStackObservation,
    GrayscaleObservation,
    MaxAndSkipObservation,
    ResizeObservation,
)
from nes_py.wrappers import JoypadSpace

FRAME_SKIP_COUNT = 4
FRAME_STACK_COUNT = 4
FRAME_SIZE = 84


def create_environment(level: str) -> gym.Env:
    environment = gym_super_mario_bros.make(
        f"SuperMarioBros-{level}-v0",
        render_mode="rgb_array",
    )
    environment = JoypadSpace(environment, SIMPLE_MOVEMENT)
    environment = MarioProgressWrapper(environment)
    environment = MaxAndSkipObservation(environment, skip=FRAME_SKIP_COUNT)
    environment = GrayscaleObservation(environment)
    environment = ResizeObservation(environment, (FRAME_SIZE, FRAME_SIZE))
    return FrameStackObservation(environment, FRAME_STACK_COUNT)
