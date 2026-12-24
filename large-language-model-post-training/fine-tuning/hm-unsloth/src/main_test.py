import importlib
import sys
from unittest.mock import MagicMock

import pytest
from datasets import Dataset


class TestPrepareDatasets:
    def test_mixes_reasoning_and_chat(self, monkeypatch: pytest.MonkeyPatch) -> None:
        chat_templates = MagicMock(standardize_sharegpt=lambda dataset: dataset)
        monkeypatch.setitem(sys.modules, "unsloth", MagicMock(__spec__=MagicMock()))
        monkeypatch.setitem(sys.modules, "unsloth.chat_templates", chat_templates)
        main = importlib.import_module("main")
        datasets = {
            "cot": Dataset.from_dict(
                {"problem": ["1 + 1"] * 3, "generated_solution": ["2"] * 3},
            ),
            "train": Dataset.from_dict(
                {"conversations": [[{"role": "user", "content": "Hi"}]] * 5},
            ),
        }
        monkeypatch.setattr(main, "load_dataset", lambda _, split: datasets[split])
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = lambda conversations, **_: [
            conversation[0]["content"] for conversation in conversations
        ]

        dataset = main.prepare_datasets(tokenizer, chat_percentage=0.25)

        assert sorted(dataset["text"]) == ["1 + 1", "1 + 1", "1 + 1", "Hi"]
