import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import main
import pytest


class TestEmbedFile:
    def test_embeds_each_chunk(self, monkeypatch: pytest.MonkeyPatch) -> None:
        embedder = AsyncMock()
        embedder.embed.side_effect = len
        monkeypatch.setattr(main.coco, "use_context", lambda _: embedder)
        text = "# Title\n\n" + "word " * 800
        file = MagicMock(read_text=AsyncMock(return_value=text))
        file.file_path.path = Path("note.md")
        table = MagicMock()

        asyncio.run(main.embed_file(file, table))

        rows = [call.kwargs["row"] for call in table.declare_row.call_args_list]
        assert len(rows) > 1
        for row in rows:
            assert row.filename == "note.md"
            assert row.text == text[row.chunk_start : row.chunk_end]
            assert row.embedding == len(row.text)
