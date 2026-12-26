import pyarrow as pa
from main import advanced_search, app, dynamic_downsample


class TestMain:
    def test_serves_page(self) -> None:
        response = app.server.test_client().get("/")

        assert response.status_code == 200
        assert "Parquet Visualizer" in response.text

    def test_finds_signals_by_name(self) -> None:
        signals = ["_time", "motor_current", "motor_temperature"]

        assert advanced_search(signals, "temp") == ["motor_temperature"]

    def test_downsamples_large_signal(self) -> None:
        table = pa.table({"_time": range(100), "current": range(100)})

        x, y = dynamic_downsample(table, "_time", "current", max_points=10)

        assert len(x) == 10
        assert y.tolist() == list(range(0, 100, 10))
