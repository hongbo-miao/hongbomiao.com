from unittest.mock import MagicMock

import daft
import main
import pytest
from daft.catalog import Catalog


class TestHmDaftAnalysis:
    def test_shows_only_event_rows(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        df = daft.from_pydict(
            {
                "_event_id": ["ad7953cd-6d49-4929-8180-99555bebc255", "other"],
                "current": [1.5, 2.5],
            },
        )
        catalog = MagicMock()
        catalog.get_table.return_value.read.return_value = df
        monkeypatch.setattr(main.ray, "init", MagicMock())
        monkeypatch.setattr(main.daft, "set_runner_ray", MagicMock())
        monkeypatch.setattr(main.boto3, "client", MagicMock())
        monkeypatch.setattr(Catalog, "from_glue", lambda *_, **__: catalog)

        main.hm_daft_analysis.fn()

        output = capsys.readouterr().out
        assert "1.5" in output
        assert "2.5" not in output
