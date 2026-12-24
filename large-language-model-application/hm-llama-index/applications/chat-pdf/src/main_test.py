from pathlib import Path

import main
import pytest
from llama_index.core import MockEmbedding, Settings
from llama_index.core.llms import MockLLM


class TestChatWithPdf:
    def test_answers_from_document(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(Settings, "_embed_model", MockEmbedding(embed_dim=4))
        monkeypatch.setattr(Settings, "_llm", MockLLM())
        document_path = tmp_path / "file.txt"
        document_path.write_text("Gravity pulls objects together.")

        answer = main.chat_with_pdf(document_path, "What is gravity?")

        assert "Gravity pulls objects together." in answer
        assert "What is gravity?" in answer
