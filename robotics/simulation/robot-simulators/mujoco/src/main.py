import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
from benchmark import (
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

STACK = "mujoco"


def main() -> None:
    parser = argparse.ArgumentParser()
    add_scene_publisher_argument(parser)
    args = parser.parse_args()

    # Read at import: render on the GPU without a display.
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco  # noqa: PLC0415 - must be imported after MUJOCO_GL is set

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    hinge_qpos = model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hinge")
    ]
    box_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box")
    bob_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bob")
    data.qpos[hinge_qpos] = INITIAL_ANGLE
    mujoco.mj_forward(model, data)

    recorder = Recorder(STACK, args.scene_publisher)
    pendulum_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pendulum")

    def record() -> None:
        bob = data.geom_xpos[bob_geom]
        recorder.add(
            data.time,
            pendulum_angle_from_bob(bob[0], bob[2]),
            data.xpos[box_body][2],
            {
                name: (tuple(data.xpos[i]), xyzw_from_wxyz(tuple(data.xquat[i])))
                for name, i in (("pendulum", pendulum_body), ("box", box_body))
            },
        )

    record()
    renderer = mujoco.Renderer(model, height=720, width=1280)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.5, 0.0, 0.8)
    camera.distance, camera.azimuth, camera.elevation = 3.5, 90.0, -15.0
    frames = []
    steps_per_frame = round(1 / FPS / DT)
    wall = time.perf_counter()
    for step in range(STEPS):
        mujoco.mj_step(model, data)
        # mj_step computes poses before integrating, so refresh them for the new time.
        mujoco.mj_forward(model, data)
        record()
        if step % steps_per_frame == 0:
            renderer.update_scene(data, camera)
            frames.append(renderer.render())
    logger.info(
        f"Simulated {STEPS} steps in {time.perf_counter() - wall:.2f} s wall time (incl. rendering)",
    )
    recorder.save()
    save_video(STACK, frames)


if __name__ == "__main__":
    setup_logging()
    main()
