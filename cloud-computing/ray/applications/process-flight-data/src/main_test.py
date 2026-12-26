import importlib
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest


class TestProcessFlightData:
    def test_logs_aircraft_with_many_flight_hours(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ENVIRONMENT", "test")
        monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test")
        monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "test")
        monkeypatch.setenv("MLFLOW_TRACKING_SERVER_HOST", "localhost")
        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "test")
        main = importlib.import_module("main")
        artifacts = []
        mlflow = MagicMock()
        mlflow.log_artifact = lambda path: artifacts.append(Path(path).read_text())
        monkeypatch.setattr(main, "mlflow", mlflow)
        process_flight_data = main.process_flight_data._function  # noqa: SLF001

        df = process_flight_data(
            "localhost",
            "user",
            "password",
            "experiment",
            {
                "aircraft_type": ["A320", "A380"],
                "flight_duration_hours": [2, 12],
                "number_of_flights": [100, 50],
            },
            1,
        )

        assert isinstance(df, pl.DataFrame)
        assert df["total_flight_hours"].to_list() == [600]
        assert "A380,12,50,600" in artifacts[0]
