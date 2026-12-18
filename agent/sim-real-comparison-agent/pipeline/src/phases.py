from dataclasses import dataclass

import numpy as np

# Defaults: the commanded gripper opens past this to start a grasp and drops below it to close
GRIPPER_OPEN_THRESHOLD_PCT = 20.0
# Defaults: the lift joint counts as moving once it leaves its peak (or its start) by this much
SHOULDER_MARGIN_DEG = 5.0
PHASE_ORDER = ("rest", "reach", "grasp", "retract", "settle")


@dataclass(frozen=True)
class Phase:
    name: str
    start: int  # first frame index, inclusive
    end: int  # last frame index, exclusive


@dataclass(frozen=True)
class Event:
    name: str
    frame: int
    value: float
    description: str


def first_index(mask: np.ndarray, offset: int = 0) -> int | None:
    hits = np.flatnonzero(mask)
    return offset + int(hits[0]) if len(hits) else None


def segment(
    commanded_gripper_pct: np.ndarray,
    gripper_pct: np.ndarray,
    shoulder_lift_deg: np.ndarray,
    open_threshold: float = GRIPPER_OPEN_THRESHOLD_PCT,
    margin: float = SHOULDER_MARGIN_DEG,
) -> tuple[list[Phase], list[Event]]:
    """
    Split one pick episode into rest, reach, grasp, retract and settle.

    The gripper command marks reach (opens) and grasp (closes); the shoulder marks
    retract (leaves its peak after the grasp) and settle (back near its start).
    """
    frame_count = len(commanded_gripper_pct)
    is_open = commanded_gripper_pct > open_threshold
    open_frame = first_index(is_open)
    if open_frame is None:
        return [Phase("unsegmented", 0, frame_count)], []

    close_frame = first_index(~is_open[open_frame:], open_frame)
    if close_frame is None:
        close_frame = frame_count

    retract_frame = frame_count
    if close_frame < frame_count:
        lift_after_close = shoulder_lift_deg[close_frame:]
        peak = np.maximum.accumulate(lift_after_close)
        found = first_index(peak - lift_after_close > margin, close_frame)
        retract_frame = found if found is not None else frame_count

    settle_frame = frame_count
    if retract_frame < frame_count:
        rest_lift = float(np.median(shoulder_lift_deg[: max(1, min(5, open_frame))]))
        found = first_index(
            shoulder_lift_deg[retract_frame:] < rest_lift + margin,
            retract_frame,
        )
        settle_frame = found if found is not None else frame_count

    bounds = (0, open_frame, close_frame, retract_frame, settle_frame, frame_count)
    phases = [
        Phase(name, start, end)
        for name, start, end in zip(PHASE_ORDER, bounds[:-1], bounds[1:], strict=True)
        if end > start
    ]

    events = [
        Event(
            "gripper_open_command",
            open_frame,
            float(commanded_gripper_pct[open_frame]),
            "Gripper commanded open",
        ),
    ]
    if close_frame < frame_count:
        events.append(
            Event(
                "gripper_close_command",
                close_frame,
                float(commanded_gripper_pct[close_frame]),
                "Gripper commanded closed",
            ),
        )
    if retract_frame < frame_count:
        # A closed gripper that stays wider than at the start is holding something
        events.append(
            Event(
                "grip_hold",
                retract_frame,
                float(gripper_pct[retract_frame] - gripper_pct[0]),
                "Gripper opening above its start when the arm retracts",
            ),
        )
        events.append(
            Event(
                "retract_start",
                retract_frame,
                float(shoulder_lift_deg[retract_frame]),
                "Shoulder starts lifting back",
            ),
        )
    if settle_frame < frame_count:
        events.append(
            Event(
                "back_at_rest",
                settle_frame,
                float(shoulder_lift_deg[settle_frame]),
                "Shoulder back near its start",
            ),
        )
    return phases, events
