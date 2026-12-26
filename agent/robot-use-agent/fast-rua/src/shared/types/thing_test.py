import numpy as np
from shared.types.thing import Thing


def test_thing_prints_like_fast_rua() -> None:
    thing = Thing(
        label="red cube",
        center_xyz=np.array([0.5, -0.1, 0.02]),
        top=0.04,
        size=(0.041, 0.04, 0.04),
        grip_yaw=12.0,
        on_z=0.0,
        views=["agentview", "wrist"],
        id=3,
    )
    assert repr(thing) == (
        "Thing#3 'red cube'  center (0.500, -0.100, 0.020)  top 0.040  size 0.041\u00d70.040\u00d70.040 "
        "grip_yaw 12°  on z 0.000  2 views (agentview, wrist)"
    )
