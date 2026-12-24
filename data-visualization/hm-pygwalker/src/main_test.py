from unittest.mock import create_autospec

import main
import polars as pl
import pygwalker as pyg
import pytest


class TestMain:
    def test_explores_dataset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        df = pl.DataFrame({"country": ["Canada"], "year": [2007], "pop": [33390141]})
        walk = create_autospec(pyg.walk)
        monkeypatch.setattr(pl, "read_csv", lambda _url: df)
        monkeypatch.setattr(pyg, "walk", walk)

        main.main()

        assert walk.call_args.kwargs["dataset"] is df
        assert "gwalker-" in pyg.to_html(df)
