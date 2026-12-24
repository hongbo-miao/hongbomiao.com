from pathlib import Path

import main
import optuna
import pytest


class TestMain:
    def test_finds_minimum(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)

        main.main()

        study = optuna.load_study(study_name="my-study", storage="sqlite:///db.sqlite3")
        assert len(study.trials) == 100
        assert study.best_value < 1000
