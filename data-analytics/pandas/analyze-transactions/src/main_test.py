import tempfile
from pathlib import Path

import main
import pandas as pd
import pytest


class TestMain:
    def test_analyzes_transactions(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        transactions = pd.DataFrame(
            {"EXP_TYPE": ["Food", "Food", "Fuel"], "AMOUNT": [10, 20, 5]},
        )
        transactions.to_parquet(tmp_path / "transactions.parquet")
        monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

        main.main()

        assert "Total transaction amount: 35" in caplog.text
