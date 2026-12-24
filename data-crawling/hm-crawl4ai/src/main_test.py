import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, create_autospec

import main
import pytest
from crawl4ai import AsyncWebCrawler


class TestMain:
    def test_saves_page_as_markdown(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        crawler = create_autospec(AsyncWebCrawler, instance=True)
        crawler.arun.return_value = SimpleNamespace(markdown="# Business")
        monkeypatch.setattr(
            AsyncWebCrawler,
            "__aenter__",
            AsyncMock(return_value=crawler),
        )
        monkeypatch.setattr(AsyncWebCrawler, "__aexit__", AsyncMock())

        asyncio.run(main.main())

        assert (tmp_path / "output.md").read_text() == "# Business"
