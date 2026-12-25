"""Stream a run into a Rerun Relay; all stacks share one recording and timeline."""

import math
import os

import rerun as rr
import rerun.blueprint as rrb
from scene_description import Shape, load_scene
from scene_publisher import LANE_SPACING, STACK_ORDER, Pose

STACK_COLORS = {
    "mujoco": (230, 85, 60),
    "newton": (70, 160, 90),
    "genesis-world": (60, 120, 220),
    "isaac-lab-physx": (240, 170, 40),
    "isaac-lab-newton": (160, 90, 200),
}
BLUEPRINT = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(name="Scene", origin="/world"),
        rrb.Vertical(
            rrb.TimeSeriesView(
                name="Pendulum angle (deg)",
                origin="/plots/pendulum_angle",
            ),
            rrb.TimeSeriesView(name="Box centre height (m)", origin="/plots/box_z"),
        ),
        column_shares=[3, 2],
    ),
    collapse_panels=True,
)


def shape_archetype(shape: Shape, label: str | None = None) -> rr.AsComponents:
    common = {
        "colors": [tuple(round(c * 255) for c in shape.rgba)],
        "fill_mode": "solid",
        "labels": [label] if label else None,
    }
    if shape.kind == "box":
        return rr.Boxes3D(half_sizes=[shape.size], centers=[shape.position], **common)
    if shape.kind == "capsule":
        radius, length = shape.size
        return rr.Capsules3D(
            lengths=[length],
            radii=[radius],
            translations=[shape.position],
            quaternions=[shape.rotation],
            **common,
        )
    return rr.Ellipsoids3D(
        half_sizes=[(shape.size[0],) * 3],
        centers=[shape.position],
        **common,
    )


class RerunExporter:
    def __init__(self, stack: str) -> None:
        self.stack = stack
        self.root = f"/world/{stack}"
        rr.init(
            "robot-simulators",
            recording_id=os.environ.get("RERUN_RECORDING_ID", "robot-simulators"),
        )
        rr.connect_grpc(os.environ.get("RERUN_URL"), default_blueprint=BLUEPRINT)

        rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        half_width = (len(STACK_ORDER) - 1) * LANE_SPACING / 2
        ground = Shape(
            "box",
            (0.5, half_width, -0.001),
            (0, 0, 0, 1),
            (1.5, half_width + 0.6, 0.0),
            (0.25, 0.3, 0.35, 1),
        )
        rr.log("/world/ground", shape_archetype(ground), static=True)

        rr.log(
            self.root,
            rr.Transform3D(
                translation=(0.0, STACK_ORDER.index(stack) * LANE_SPACING, 0.0),
            ),
            static=True,
        )
        for body in load_scene():
            for i, shape in enumerate(body.shapes):
                label = stack if body.name == "box" else None
                rr.log(
                    f"{self.root}/{body.name}/shapes/{i}",
                    shape_archetype(shape, label),
                    static=True,
                )
        for plot in ("pendulum_angle", "box_z"):
            rr.log(
                f"/plots/{plot}/{stack}",
                rr.SeriesLines(colors=[STACK_COLORS[stack]], names=[stack]),
                static=True,
            )

    def log_frame(
        self,
        t: float,
        poses: dict[str, Pose],
        scalars: dict[str, float],
    ) -> None:
        rr.set_time("sim_time", duration=t)
        for name, (position, quaternion) in poses.items():
            rr.log(
                f"{self.root}/{name}",
                rr.Transform3D(translation=position, quaternion=quaternion),
            )
        for name, value in scalars.items():
            rr.log(
                f"/plots/{name}/{self.stack}",
                rr.Scalars(math.degrees(value) if name == "pendulum_angle" else value),
            )

    def close(self) -> None:
        rr.disconnect()
