import json
import sqlite3
from dataclasses import dataclass
from typing import cast

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
)
from shop import SCHEMA, Question, run_sql, score_answer

MAX_TURNS = 5
TOOLS: list[ChatCompletionFunctionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run one read-only SQLite query on the shop database.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


@dataclass(frozen=True)
class Attempt:
    question: Question
    steps: list[str]
    response: str
    score: float


def run_agent(
    client: OpenAI,
    connection: sqlite3.Connection,
    instructions: str,
    question: Question,
) -> Attempt:
    """Let the model query the database until it answers, and keep every step for reflection."""
    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": f"{instructions}\n\nDatabase schema:\n{SCHEMA}"},
        {"role": "user", "content": question.text},
    ]
    steps = []
    response = ""
    for _ in range(MAX_TURNS):
        message = (
            client.chat.completions.create(
                model="agent",
                messages=messages,
                tools=TOOLS,
                temperature=0,
                max_tokens=512,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            .choices[0]
            .message
        )
        response = message.content or ""
        if not message.tool_calls:
            break
        messages.append(
            cast("ChatCompletionMessageParam", message.model_dump(exclude_none=True)),
        )
        for tool_call in message.tool_calls:
            if tool_call.type != "function":
                continue
            try:
                query = str(json.loads(tool_call.function.arguments)["query"])
                result = run_sql(connection, query)
            except (json.JSONDecodeError, KeyError, TypeError):
                query = tool_call.function.arguments
                result = 'Error: call run_sql with {"query": "..."}'
            steps.append(f"run_sql: {query}\n{result}")
            messages.append(
                {"role": "tool", "tool_call_id": tool_call.id, "content": result},
            )
    return Attempt(question, steps, response, score_answer(question, response))
