import importlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


class TestChatWithPdf:
    def test_answers_from_relevant_chunk(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test")
        monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
        main = importlib.import_module("main")
        model = MagicMock()
        model.encode.side_effect = lambda texts: np.array(
            [[text.count("cat") + 0.1, text.count("dog")] for text in texts],
            dtype=np.float32,
        )
        client = MagicMock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Cats purr."))],
        )
        chunks = ["cat purrs", "dog barks", "dog runs", "dog eats"]
        monkeypatch.setattr(main, "process_pdf", lambda _path: chunks)
        monkeypatch.setattr(main, "SentenceTransformer", lambda _name: model)
        monkeypatch.setattr(main, "create_openai_client", lambda: client)

        answer = main.chat_with_pdf(Path("file.pdf"), "What does a cat do?")

        assert answer == "Cats purr."
        prompt = client.chat.completions.create.call_args.kwargs["messages"][1]
        assert "Context: cat purrs" in prompt["content"]
