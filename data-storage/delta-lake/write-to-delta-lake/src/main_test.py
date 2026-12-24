import importlib
from pathlib import Path

import pytest
from deltalake import DeltaTable


class TestMain:
    def test_writes_delta_table(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ENVIRONMENT", "test")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        monkeypatch.setenv("S3_PATH", str(tmp_path / "motor"))
        main = importlib.import_module("main")

        main.main(row_count=3)

        table = DeltaTable(tmp_path / "motor").to_pyarrow_table()
        assert table.num_rows == 3
        assert table.column_names == ["timestamp", "current", "voltage", "temperature"]
