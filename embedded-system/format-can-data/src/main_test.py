from unittest.mock import Mock

import can
import cantools
import main
import pytest


class TestMain:
    def test_sends_engine_speed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bus = Mock(spec=can.BusABC)
        monkeypatch.setattr(can.interface, "Bus", lambda *_args, **_kwargs: bus)

        main.main()

        frame = bus.send.call_args.args[0]
        dbc = cantools.database.load_file("src/dbc/engine.dbc")
        signals = dbc.decode_message(frame.arbitration_id, frame.data)
        assert signals["EngineSpeed"] == pytest.approx(200.1, abs=0.1)
