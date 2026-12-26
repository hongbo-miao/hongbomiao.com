import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

import firecrawl
import pytest


class TestMain:
    def test_saves_page_as_markdown(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
        main = importlib.import_module("main")
        monkeypatch.chdir(tmp_path)
        app = create_autospec(firecrawl.Firecrawl(api_key="fc-test"))
        app.scrape.return_value = SimpleNamespace(markdown="# Firecrawl")
        monkeypatch.setattr(main, "Firecrawl", MagicMock(return_value=app))

        main.main()

        assert (tmp_path / "output.md").read_text() == "# Firecrawl"
