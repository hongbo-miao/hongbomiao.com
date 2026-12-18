import pyarrow as pa
from segmentation import threshold

PARAMS = {
    "signal": "speed_mps",
    "threshold": 0.5,
    "below": "stopped",
    "above": "moving",
}


class TestThreshold:
    def test_phases_follow_crossings(self) -> None:
        frames = pa.table({"speed_mps": [0.0, 0.0, 1.0, 2.0, 0.1]})
        phases, events = threshold(frames, PARAMS)
        assert [(p.name, p.start, p.end) for p in phases] == [
            ("stopped", 0, 2),
            ("moving", 2, 4),
            ("stopped", 4, 5),
        ]
        assert [(e.name, e.frame) for e in events] == [
            ("moving_start", 2),
            ("stopped_start", 4),
        ]

    def test_empty_episode_has_no_phases(self) -> None:
        assert threshold(
            pa.table({"speed_mps": pa.array([], pa.float64())}),
            PARAMS,
        ) == ([], [])
