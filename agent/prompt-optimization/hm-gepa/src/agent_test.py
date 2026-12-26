from types import SimpleNamespace
from unittest.mock import MagicMock

from openai.types.chat import ChatCompletionMessage
from shop import Question, build_database

import agent


class TestRunAgent:
    def test_queries_then_answers(self) -> None:
        tool_call = {
            "id": "1",
            "type": "function",
            "function": {
                "name": "run_sql",
                "arguments": '{"query": "SELECT 41 + 1 AS total"}',
            },
        }
        replies = [
            ChatCompletionMessage(role="assistant", content="", tool_calls=[tool_call]),
            ChatCompletionMessage(role="assistant", content="Answer: 42"),
        ]
        client = MagicMock()
        client.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=reply)])
            for reply in replies
        ]
        question = Question(text="What is 41 + 1?", sql="", answer=42, rules=())

        attempt = agent.run_agent(client, build_database(), "Answer.", question)

        assert attempt.steps == ["run_sql: SELECT 41 + 1 AS total\ntotal\n42"]
        assert attempt.score == 1
