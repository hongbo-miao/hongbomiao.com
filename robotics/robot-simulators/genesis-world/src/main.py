import argparse
import logging
import sys
import time
from pathlib import Path

import genesis as gs
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from benchmark import (
    ARM_LENGTH,
    DT,
    FPS,
    INITIAL_ANGLE,
    SCENE_XML,
    STEPS,
    Recorder,
    add_scene_publisher_argument,
    pendulum_angle_from_bob,
    save_video,
    setup_logging,
)
from scene_publisher import xyzw_from_wxyz

logger = logging.getLogger(__name__)

STACK = "genesis-world"
CAMERA_POS = (0.5, -3.5, 1.5)
CAMERA_LOOKAT = (0.5, 0.0, 0.8)
BOB_LOCAL = np.array([0.0, 0.0, -ARM_LENGTH])


def rotate(quat_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by a unit quaternion stored as (w, x, y, z), Genesis's layout."""
    w, q = quat_wxyz[0], quat_wxyz[1:]
    return v + 2.0 * np.cross(q, np.cross(q, v) + w * v)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_scene_publisher_argument(parser)
    args = parser.parse_args()

    gs.init(backend=gs.gpu, logging_level="warning")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=DT),
        show_viewer=False,
    )
    # Genesis adds 0.1 kg*m^2 armature to every joint by default.
    entity = scene.add_entity(gs.morphs.MJCF(file=str(SCENE_XML), default_armature=0.0))
    camera = scene.add_camera(
        res=(1280, 720),
        pos=CAMERA_POS,
        lookat=CAMERA_LOOKAT,
        fov=50,
    )
    scene.build()

    entity.set_dofs_position(
        [INITIAL_ANGLE],
        dofs_idx_local=entity.get_joint("hinge").dofs_idx_local,
    )
    pendulum = entity.get_link("pendulum").idx_local
    box = entity.get_link("box").idx_local

    recorder = Recorder(STACK, args.scene_publisher)

    def record(t: float) -> None:
        pos = entity.get_links_pos().cpu().numpy()
        quat = entity.get_links_quat().cpu().numpy()
        bob = pos[pendulum] + rotate(quat[pendulum], BOB_LOCAL)
        recorder.add(
            t,
            pendulum_angle_from_bob(bob[0], bob[2]),
            pos[box][2],
            {
                name: (tuple(pos[i]), xyzw_from_wxyz(tuple(quat[i])))
                for name, i in (("pendulum", pendulum), ("box", box))
            },
        )

    steps_per_frame = round(1 / FPS / DT)
    frames = []
    t = 0.0
    record(t)
    wall = time.perf_counter()
    for step in range(STEPS):
        scene.step()
        t += DT
        record(t)
        if step % steps_per_frame == 0:
            rgb, *_ = camera.render(rgb=True)
            frames.append(np.asarray(rgb))
    logger.info(
        f"Simulated {STEPS} steps in {time.perf_counter() - wall:.2f} s wall time (incl. rendering)",
    )
    recorder.save()
    save_video(STACK, frames)


if __name__ == "__main__":
    setup_logging()
    main()
