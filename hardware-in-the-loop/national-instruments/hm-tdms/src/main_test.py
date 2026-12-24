from pathlib import Path

import main
import polars as pl


class TestMain:
    def test_converts_tdms_to_parquet(self, tmp_path: Path) -> None:
        main.main(str(tmp_path), "iot.tdms", 10)

        df = pl.read_parquet(tmp_path / "motor.parquet")
        assert df.columns == ["timestamp", "current", "voltage", "temperature"]
        assert df.height == 10
