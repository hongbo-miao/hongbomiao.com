import re
from pathlib import Path

import main
import pandas as pd
import pytest


class TestMain:
    def test_trains_and_evaluates_predictor(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)
        fit = main.TabularPredictor.fit
        monkeypatch.setattr(
            main.TabularPredictor,
            "fit",
            lambda predictor, data: fit(predictor, data, hyperparameters={"RF": {}}),
        )
        dataset_path = tmp_path / "train.csv"
        pd.DataFrame(
            {"value": range(100), "label": [int(i >= 50) for i in range(100)]},
        ).to_csv(dataset_path, index=False)

        main.main(str(dataset_path), "label")

        accuracy = re.search(r"'accuracy': ([\d.]+)", caplog.text)
        assert accuracy
        assert float(accuracy[1]) > 0.9
        assert "RandomForest" in caplog.text
