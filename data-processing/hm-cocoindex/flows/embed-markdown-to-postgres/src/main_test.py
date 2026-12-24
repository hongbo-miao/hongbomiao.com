import importlib
from unittest.mock import MagicMock

import cocoindex
import pytest


class TestEmbedMarkdownToPostgres:
    def test_exports_embedded_chunks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Keep the plain function, because building a real flow needs Postgres
        monkeypatch.setattr(
            cocoindex,
            "flow_def",
            lambda **_: lambda function: function,
        )
        main = importlib.import_module("main")
        flow_builder = MagicMock()
        data_scope = MagicMock()

        main.embed_markdown_to_postgres(flow_builder, data_scope)

        source = flow_builder.add_source.call_args.args[0]
        assert source.path == "data"
        embeddings = data_scope.add_collector.return_value
        assert set(embeddings.collect.call_args.kwargs) == {
            "filename",
            "location",
            "text",
            "embedding",
        }
        vector_index = embeddings.export.call_args.kwargs["vector_indexes"][0]
        assert vector_index.field_name == "embedding"
