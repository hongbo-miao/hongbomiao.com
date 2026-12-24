import main
import pytest
from serial.tools import list_ports
from serial.tools.list_ports_common import ListPortInfo


class TestMain:
    def test_lists_ports(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.setattr(
            list_ports,
            "comports",
            lambda: [ListPortInfo("/dev/ttyUSB0")],
        )

        main.main()

        assert "/dev/ttyUSB0" in caplog.text
