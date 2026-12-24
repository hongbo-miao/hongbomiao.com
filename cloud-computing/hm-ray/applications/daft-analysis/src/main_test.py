from unittest.mock import MagicMock

import daft
import main
import pytest
from daft.catalog import Catalog


class TestAnalyze:
    def test_shows_only_event_rows(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        df = daft.from_pydict(
            {
                "_event_id": ["event-1", "event-2"],
                "_time": [1, 2],
                "current": [1.5, 2.5],
                "voltage": [10.5, 20.5],
                "temperature": [30.5, 40.5],
            },
        )
        catalog = MagicMock()
        catalog.get_table.return_value.read.return_value = df
        monkeypatch.setattr(main.boto3, "client", MagicMock())
        monkeypatch.setattr(Catalog, "from_glue", lambda *_, **__: catalog)
        monkeypatch.setattr(main, "get_event_id", lambda _name: "event-2")

        main.analyze._function("experiment-1")  # noqa: SLF001

        output = capsys.readouterr().out
        assert "20.5" in output
        assert "10.5" not in output
