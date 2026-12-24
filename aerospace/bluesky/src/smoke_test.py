import bluesky
import pytest


class TestSmoke:
    def test_aircraft_flies_north(self) -> None:
        bluesky.init(mode="sim", detached=True)
        bluesky.traf.cre("HM001", "A320", 52.0, 4.0, 0.0, 10_000.0, 200.0)

        for _ in range(20):
            bluesky.sim.step()

        assert bluesky.traf.id == ["HM001"]
        assert bluesky.traf.lat[0] > 52
        assert bluesky.traf.lon[0] == pytest.approx(4, abs=1e-3)
