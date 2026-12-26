import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import main
import pytest
from openai.types.chat import ChatCompletionMessage


class FakeClient:
    """Plays both models: the teacher adds a rule and the agent only follows it once told."""

    def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
        del kwargs
        connection = main.build_database()
        self.answers = {q.text: q.answer for q in main.build_questions(connection)}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(
        self,
        model: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,  # noqa: ANN401
    ) -> SimpleNamespace:
        del kwargs
        if model == "teacher":
            content = "```\nFollow the house rules.\n```"
        elif "house rules" in messages[0]["content"].lower():
            content = f"Answer: {self.answers[messages[1]['content']]}"
        else:
            content = "Answer: -1"
        message = ChatCompletionMessage(role="assistant", content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class TestMain:
    def test_gepa_finds_the_better_prompt(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(main, "OpenAI", FakeClient)
        monkeypatch.setattr(main, "OUTPUT_DIRECTORY", tmp_path)
        monkeypatch.setattr(main, "MAX_ATTEMPTS", 100)

        main.main()

        report = json.loads((tmp_path / "report.json").read_text())
        assert report["starting"]["all"] == 0
        assert report["gepa"]["all"] == 1
        assert (tmp_path / "best-prompt.md").read_text() == "Follow the house rules.\n"
