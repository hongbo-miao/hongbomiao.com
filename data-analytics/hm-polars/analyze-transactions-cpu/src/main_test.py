import re
import tempfile
from pathlib import Path

import main
import polars as pl
import pytest


class TestMain:
    def test_analyzes_transactions(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        transactions = pl.DataFrame(
            {"EXP_TYPE": ["Food", "Food", "Fuel"], "AMOUNT": [10, 20, 5]},
        )
        transactions.write_parquet(tmp_path / "transactions.parquet")
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        main.main()

        total = next(m for m in caplog.messages if m.startswith("Total transaction"))
        assert re.search(r"\b35\b", total)
