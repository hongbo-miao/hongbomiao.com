"""
Phase segmentation methods, by name. An experiment's segmentation.method picks one.

A method takes one episode's frames (sorted by frame_index) and the experiment's params,
and returns phases (frame ranges that cover the episode, in order) and point events.
Add a method with a function here and an entry in METHODS.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from phases import Event, Phase, segment


def gripper_cycle(
    frames: pa.Table,
    params: dict[str, Any],
) -> tuple[list[Phase], list[Event]]:
    """Pick and place: rest, reach, grasp, retract, settle from a gripper command and a lift joint."""
    return segment(
        frames[params["gripper_command"]].to_numpy(),
        frames[params["gripper"]].to_numpy(),
        frames[params["lift"]].to_numpy(),
        open_threshold=float(params.get("open_threshold", 20.0)),
        margin=float(params.get("margin", 5.0)),
    )


def whole_episode(
    frames: pa.Table,
    params: dict[str, Any],  # noqa: ARG001
) -> tuple[list[Phase], list[Event]]:
    """Return one phase for the whole episode, for tasks without a known structure yet."""
    return [Phase("episode", 0, len(frames))], []


def threshold(
    frames: pa.Table,
    params: dict[str, Any],
) -> tuple[list[Phase], list[Event]]:
    """
    Split where one signal crosses a threshold, for any platform.

    params: signal, threshold, below and above (phase names), e.g. altitude_m above 0.5 m is
    airborne for a drone, speed_mps above 0.5 is moving for a car. Each crossing is an event.
    """
    values = frames[params["signal"]].to_numpy(zero_copy_only=False)
    if len(values) == 0:
        return [], []
    level = float(params["threshold"])
    names = (params["below"], params["above"])
    above = np.nan_to_num(values, nan=-np.inf) > level
    starts = [0, *(np.flatnonzero(np.diff(above)) + 1).tolist()]
    ends = [*starts[1:], len(values)]
    phases = [
        Phase(names[int(above[start])], start, end)
        for start, end in zip(starts, ends, strict=True)
    ]
    events = [
        Event(
            f"{names[int(above[start])]}_start",
            start,
            float(values[start]),
            f"{params['signal']} crosses {level:g}",
        )
        for start in starts[1:]
    ]
    return phases, events


METHODS: dict[
    str,
    Callable[[pa.Table, dict[str, Any]], tuple[list[Phase], list[Event]]],
] = {
    "gripper_cycle": gripper_cycle,
    "threshold": threshold,
    "whole_episode": whole_episode,
}


def segmenter(
    name: str,
) -> Callable[[pa.Table, dict[str, Any]], tuple[list[Phase], list[Event]]]:
    if name not in METHODS:
        message = f"Unknown segmentation method {name}; known: {sorted(METHODS)}"
        raise KeyError(message)
    return METHODS[name]
