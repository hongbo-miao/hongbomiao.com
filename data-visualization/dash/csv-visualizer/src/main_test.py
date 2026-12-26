import main
import polars as pl
import pytest
from dash import Dash


class TestMain:
    def test_lists_countries_in_dropdown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        apps: list[Dash] = []
        df = pl.DataFrame({"country": ["Canada"], "year": [2007], "pop": [33390141]})
        monkeypatch.setattr(pl, "read_csv", lambda _url: df)
        monkeypatch.setattr(Dash, "run", lambda app, **_kwargs: apps.append(app))

        main.main()

        assert apps[0].layout["dropdown-selection"].options == ["Canada"]
