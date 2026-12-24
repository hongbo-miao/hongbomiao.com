from unittest.mock import Mock

import main
import networkx as nx
import pytest


class TestMain:
    def test_finds_shortest_path(self) -> None:
        graph = main.create_network()

        assert nx.shortest_path(graph, "A", "E", weight="weight") == [
            "A",
            "B",
            "E",
        ]

    def test_analyzes_and_draws_network(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        show = Mock()
        monkeypatch.setattr(main.plt, "show", show)

        main.main()

        assert "A to D: ['A', 'B', 'C', 'D'] (distance: 6)" in caplog.text
        show.assert_called_once()
