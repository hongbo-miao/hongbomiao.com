from pathlib import Path

import main
import numpy as np
import pytest


class TestMain:
    def test_reports_error_against_exact_pendulum(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.setattr(main, "RESULTS_DIR", tmp_path)
        t = np.linspace(0.0, main.DURATION, 10)
        rows = np.column_stack([t, main.reference_pendulum(t), np.full(10, 0.1)])
        np.savetxt(
            tmp_path / "exact.csv",
            rows,
            delimiter=",",
            header="t,pendulum_angle,box_z",
            comments="",
        )

        main.main()

        assert "0.0000         0.1000           0.1000" in caplog.text
        assert (tmp_path / "report.png").exists()
