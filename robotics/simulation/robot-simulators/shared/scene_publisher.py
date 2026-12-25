"""Tool-agnostic interface for streaming a run to a visualizer."""

from typing import Protocol

# World position (x, y, z) and quaternion (x, y, z, w) of a body.
Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]

PUBLISHERS = ("none", "rerun")
STACK_ORDER = (
    "mujoco",
    "newton",
    "genesis-world",
    "isaac-lab-physx",
    "isaac-lab-newton",
)
LANE_SPACING = 0.6  # metres


class ScenePublisher(Protocol):
    def log_frame(
        self,
        t: float,
        poses: dict[str, Pose],
        scalars: dict[str, float],
    ) -> None: ...

    def close(self) -> None: ...


class NullPublisher:
    def log_frame(
        self,
        t: float,
        poses: dict[str, Pose],
        scalars: dict[str, float],
    ) -> None:
        pass

    def close(self) -> None:
        pass


def create_scene_publisher(kind: str, stack: str) -> ScenePublisher:
    if kind == "rerun":
        from rerun_exporter import RerunExporter  # noqa: PLC0415

        return RerunExporter(stack)
    return NullPublisher()


def xyzw_from_wxyz(
    quat: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w, x, y, z = quat
    return (x, y, z, w)
