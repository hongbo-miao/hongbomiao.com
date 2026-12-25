import argparse
import logging
import sys
import time
from pathlib import Path

import newton
import numpy as np
import pyglet
import warp as wp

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

logger = logging.getLogger(__name__)

STACK = "newton"
BOB_LOCAL = np.array([0.0, 0.0, -ARM_LENGTH])


def rotate(quat_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v by a unit quaternion stored as (x, y, z, w), Warp's layout."""
    q, w = quat_xyzw[:3], quat_xyzw[3]
    return v + 2.0 * np.cross(q, np.cross(q, v) + w * v)


def build_model() -> tuple[newton.Model, dict[str, int], newton.State]:
    """Load the scene at the release angle."""
    builder = newton.ModelBuilder()
    builder.add_mjcf(str(SCENE_XML))
    model = builder.finalize()

    body = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(model.body_label)}
    joint = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(model.joint_label)}
    hinge_q = int(model.joint_q_start.numpy()[joint["hinge"]])

    joint_q = model.joint_q.numpy()
    joint_q[hinge_q] = INITIAL_ANGLE
    model.joint_q.assign(joint_q)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    return model, body, state


def main() -> None:
    parser = argparse.ArgumentParser()
    add_scene_publisher_argument(parser)
    args = parser.parse_args()

    model, body, state_0 = build_model()
    state_1 = model.state()
    control = model.control()
    solver = newton.solvers.SolverMuJoCo(model)

    pyglet.options["headless"] = True  # render with EGL, no display needed
    viewer = newton.viewer.ViewerGL(width=1280, height=720, headless=True)
    viewer.set_model(model)
    viewer.set_camera(pos=wp.vec3(0.5, -3.5, 1.5), pitch=-10.0, yaw=90.0)

    recorder = Recorder(STACK, args.scene_publisher)

    def record(t: float) -> None:
        body_q = state_0.body_q.numpy()
        pendulum = body_q[body["pendulum"]]
        bob = pendulum[:3] + rotate(pendulum[3:], BOB_LOCAL)
        recorder.add(
            t,
            pendulum_angle_from_bob(bob[0], bob[2]),
            body_q[body["box"]][2],
            {
                name: (tuple(body_q[body[name]][:3]), tuple(body_q[body[name]][3:]))
                for name in ("pendulum", "box")
            },
        )

    steps_per_frame = round(1 / FPS / DT)
    frames = []
    t = 0.0
    record(t)
    wall = time.perf_counter()
    for step in range(STEPS):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        t += DT
        record(t)
        if step % steps_per_frame == 0:
            viewer.begin_frame(t)
            viewer.log_state(state_0)
            viewer.end_frame()
            frames.append(viewer.get_frame().numpy())
    logger.info(
        f"Simulated {STEPS} steps in {time.perf_counter() - wall:.2f} s wall time (incl. rendering)",
    )
    recorder.save()
    save_video(STACK, frames)
    viewer.close()


if __name__ == "__main__":
    setup_logging()
    main()
