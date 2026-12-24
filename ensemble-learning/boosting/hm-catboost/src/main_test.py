import re
from pathlib import Path

import main
import pytest


class TestMain:
    def test_trains_and_saves_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)
        Path("output").mkdir()

        main.main()

        accuracy = re.search(r"accuracy: ([\d.]+)", caplog.text)
        assert accuracy
        assert float(accuracy[1]) > 0.9
        assert Path("output/model.cbm").exists()
        assert Path("output/model.mlmodel").exists()
