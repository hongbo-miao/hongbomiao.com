import itertools

import numpy as np
from conftest import pick_episode
from phases import segment


class TestSegment:
    def test_pick_episode_has_all_phases_in_order(self) -> None:
        vectors = pick_episode(open_frame=20, close_frame=100, shift_deg=0.0)
        phases, events = segment(vectors[:, 5], vectors[:, 5], vectors[:, 1])
        assert [phase.name for phase in phases] == [
            "rest",
            "reach",
            "grasp",
            "retract",
            "settle",
        ]
        assert phases[0].start == 0
        assert phases[-1].end == len(vectors)
        assert all(a.end == b.start for a, b in itertools.pairwise(phases))
        assert phases[1].start == 20
        assert phases[2].start == 100
        assert [event.name for event in events][:2] == [
            "gripper_open_command",
            "gripper_close_command",
        ]

    def test_episode_without_gripper_command_is_unsegmented(self) -> None:
        flat = np.full(50, 2.0, dtype=np.float32)
        phases, events = segment(flat, flat, np.zeros(50, dtype=np.float32))
        assert [(phase.name, phase.start, phase.end) for phase in phases] == [
            ("unsegmented", 0, 50),
        ]
        assert events == []

    def test_gripper_never_closing_ends_in_reach(self) -> None:
        command = np.where(np.arange(60) >= 10, 80.0, 2.0)
        phases, _ = segment(command, command, np.zeros(60))
        assert [phase.name for phase in phases] == ["rest", "reach"]
