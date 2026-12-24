import importlib
from pathlib import Path

import lancedb
import polars as pl
import pytest
from lancedb.embeddings.sentence_transformers import SentenceTransformerEmbeddings


class TestSemanticSearch:
    def test_finds_closest_quote(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(SentenceTransformerEmbeddings, "ndims", lambda _self: 2)
        monkeypatch.setattr(
            SentenceTransformerEmbeddings,
            "generate_embeddings",
            lambda _self, texts: [
                [1.0, 0.0] if "life" in str(text) else [0.0, 1.0] for text in texts
            ],
        )
        main = importlib.import_module("main")
        df = pl.DataFrame(
            {"name": ["Rick", "Morty"], "line": ["The meaning of life", "Aw geez"]},
        )

        table = main.create_and_populate_table(lancedb.connect(tmp_path), df)
        result = main.perform_semantic_search(table, "What is life?")

        assert result["name"].to_list() == ["Rick", "Morty"]
