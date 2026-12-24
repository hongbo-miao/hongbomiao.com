from pathlib import Path

import main
import pytest


class TestMain:
    def test_trains_and_plots_prediction(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(main, "TOTAL_ITERATIONS", 1)
        monkeypatch.setattr(main, "TEST_FREQUENCY", 1)

        main.main()

        assert "Iter 0001 | Total Loss" in caplog.text
        assert Path("output/000.png").exists()
