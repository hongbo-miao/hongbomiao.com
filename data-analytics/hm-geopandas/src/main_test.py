from pathlib import Path

import geodatasets
import geopandas
import main
import pytest
from shapely.geometry import Point


class TestMain:
    def test_saves_population_map(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        areas = geopandas.GeoDataFrame(
            {"POP2010": range(10)},
            geometry=[Point(x, x).buffer(1) for x in range(10)],
        )
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data").mkdir()
        monkeypatch.setattr(main.plt, "show", lambda: None)
        monkeypatch.setattr(geodatasets, "get_path", lambda name: name)
        monkeypatch.setattr(geopandas, "read_file", lambda _path: areas)

        main.main()

        saved_areas = geopandas.read_parquet(tmp_path / "data/chicago_commpop.parquet")
        assert saved_areas["POP2010"].sum() == 45
