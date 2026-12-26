import numpy as np
from metadrive.envs.metadrive_env import MetaDriveEnv


def capture_image(environment: MetaDriveEnv, sensor_name: str) -> np.ndarray:
    """Return the latest RGB image of a camera, with shape (height, width, 3)."""
    image_bgr = environment.engine.get_sensor(sensor_name).perceive(to_float=False)
    return image_bgr[..., ::-1].copy()
