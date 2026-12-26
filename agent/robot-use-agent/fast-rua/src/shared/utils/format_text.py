from shared.constants.robot import HOLDING_MIN_GAP_M
from shared.types.vector import Vector


def xyz_text(values: Vector) -> str:
    x, y, z = (float(value) for value in values)
    return f"({x:.3f}, {y:.3f}, {z:.3f})"


def wrap_degrees(angle: float) -> float:
    wrapped = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def angles_text(yaw: float) -> str:
    # + 0 turns -0 into 0, as Fast-RUA prints it.
    return f"pitch 90 yaw {round(wrap_degrees(yaw)) + 0} roll 0"


def gripper_text(width_m: float, opening: float, *, show_gap: bool) -> str:
    if width_m < HOLDING_MIN_GAP_M:
        return "closed fully (empty, or something thin)"
    gap = f" (gap ~{width_m * 100:.1f} cm)" if show_gap else ""
    return f"open {opening:.2f}{gap}"
