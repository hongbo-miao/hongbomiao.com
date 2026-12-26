from pathlib import Path

import duckdb
import main
import pytest


class TestMain:
    def test_reads_parquet_file(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        parquet_path = tmp_path / "file.parquet"
        duckdb.sql("select 'motor-1' as name").write_parquet(str(parquet_path))

        main.main(parquet_path)

        assert "motor-1" in caplog.text
