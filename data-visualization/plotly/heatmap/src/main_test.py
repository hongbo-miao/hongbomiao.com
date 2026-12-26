from pathlib import Path

import main
import pytest
from plotly.graph_objects import Figure


class TestMain:
    def test_writes_heatmap(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(Figure, "show", lambda _figure: None)

        main.main()

        assert '"type":"heatmap"' in (tmp_path / "output/heatmap.html").read_text()
