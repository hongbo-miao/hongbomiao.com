import csv
import sys
from pathlib import Path
from unittest.mock import MagicMock

import benchmark
import main
import pytest


class TestMain:
    def test_box_lands_on_ground(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("MUJOCO_GL", "disable")
        monkeypatch.setattr(sys, "argv", ["main.py"])
        monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
        monkeypatch.setattr(main, "save_video", MagicMock())
        monkeypatch.setattr("mujoco.Renderer", MagicMock(), raising=False)

        main.main()

        with (tmp_path / "mujoco.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == main.STEPS + 1
        assert float(rows[-1]["box_z"]) == pytest.approx(
            benchmark.BOX_HALF_SIZE,
            abs=0.01,
        )
