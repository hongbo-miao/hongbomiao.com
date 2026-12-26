from pathlib import Path

import main
import pytest


class TestMain:
    def test_writes_and_filters_vortex_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)

        main.main()

        anomaly_readings = caplog.messages[-1]
        assert "sensor_c" in anomaly_readings
        assert "sensor_b" not in anomaly_readings
