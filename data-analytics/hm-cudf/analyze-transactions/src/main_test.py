import importlib
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest


class TestMain:
    def test_analyzes_transactions_without_gpu(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        pd.DataFrame(
            {"EXP_TYPE": ["Food", "Food", "Fuel"], "AMOUNT": [10, 20, 5]},
        ).to_parquet(tmp_path / "transactions.parquet")
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
        monkeypatch.setitem(sys.modules, "cudf", pd)

        importlib.import_module("main").main()

        assert "Total transaction amount: 35" in caplog.text
