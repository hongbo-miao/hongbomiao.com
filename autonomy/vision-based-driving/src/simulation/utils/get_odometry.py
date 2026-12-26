from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.utils.math import wrap_to_pi
from shared.types.odometry import Odometry


def get_odometry(
    environment: MetaDriveEnv,
    previous_heading_rad: float,
    duration_s: float,
) -> Odometry:
    vehicle = environment.agent
    turned_rad = wrap_to_pi(vehicle.heading_theta - previous_heading_rad)
    return Odometry(
        speed_mps=float(vehicle.speed),
        yaw_rate_radps=float(turned_rad / duration_s),
    )
