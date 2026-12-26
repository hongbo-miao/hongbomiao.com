import logging

from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.sensors.semantic_camera import SemanticCamera
from metadrive.constants import TerrainProperty
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.obs.observation_base import DummyObservation
from simulation.types.camera_config import CameraConfig

# S is a straight road and C is a curve. The seed picks the lengths, radii and directions
ROAD_BLOCKS = "SCCSC"
STEP_DURATION_S = 0.1
MAX_STEP_COUNT = 1200
MAP_SIZE_M = 1024
MAP_PIXELS_PER_METER = 16


def create_environment(
    camera_config: CameraConfig,
    seed: int,
    *,
    has_camera: bool = True,
    has_semantic_camera: bool = False,
    chase_camera_size: tuple[int, int] | None = None,
) -> MetaDriveEnv:
    image_size = (camera_config.width_px, camera_config.height_px)
    sensors = {}
    if has_camera:
        sensors["camera"] = (RGBCamera, *image_size)
    if has_semantic_camera:
        sensors["semantic_camera"] = (SemanticCamera, *image_size)
    if chase_camera_size is not None:
        sensors["chase_camera"] = (RGBCamera, *chase_camera_size)

    # The map is one texture. If it is wider than the GPU limit, often 16384, lane lines disappear
    TerrainProperty.get_semantic_map_pixel_per_meter = lambda: MAP_PIXELS_PER_METER
    environment = MetaDriveEnv(
        {
            "map_region_size": MAP_SIZE_M,
            "map": ROAD_BLOCKS,
            "start_seed": seed,
            "num_scenarios": 1,
            "traffic_density": 0.1,
            "traffic_mode": "basic",
            "horizon": MAX_STEP_COUNT,
            "image_observation": bool(sensors),
            "agent_observation": DummyObservation,
            "sensors": sensors,
            "camera_fov": camera_config.field_of_view_deg,
            "window_size": (64, 64),
            "show_interface": False,
            # Otherwise the images are one frame late
            "multi_thread_render": False,
            "log_level": logging.ERROR,
        },
    )
    environment.reset(seed=seed)

    vehicle_node = environment.agent.origin
    for name in sensors:
        is_chase_camera = name == "chase_camera"
        environment.engine.get_sensor(name).track(
            vehicle_node,
            (0.0, -9.0, 3.5)
            if is_chase_camera
            else (0.0, camera_config.forward_offset_m, camera_config.mount_height_m),
            (0.0, -10.0, 0.0) if is_chase_camera else (0.0, 0.0, 0.0),
        )
    return environment
