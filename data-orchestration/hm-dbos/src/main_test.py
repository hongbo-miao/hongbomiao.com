import importlib
from pathlib import Path

import pytest
from dbos import DBOS


class TestMain:
    def test_retries_and_converts_payment(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        database_url = f"sqlite:///{tmp_path / 'dbos.sqlite'}"
        monkeypatch.setenv("DBOS_SYSTEM_DATABASE_URL", database_url)
        main = importlib.import_module("main")
        DBOS(config=main.dbos_config)
        DBOS.launch()
        try:
            assert main.process_payment_workflow(100.0, "EUR") == 108.0
        finally:
            DBOS.destroy()
