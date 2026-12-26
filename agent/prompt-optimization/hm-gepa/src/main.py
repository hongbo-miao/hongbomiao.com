import json
import logging
import sqlite3
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import gepa
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.utils import ScoreThresholdStopper
from openai import OpenAI
from shop import HOUSE_RULES, Question, build_database, build_questions, split_questions

from agent import Attempt, run_agent

logger = logging.getLogger(__name__)

MODEL_SERVER_URL = "http://127.0.0.1:8080/v1"
OUTPUT_DIRECTORY = Path("output")
SPLIT_SIZES = {"train": 48, "validation": 40, "test": 100}
MAX_ATTEMPTS = 600
CONCURRENCY = 4

STARTING_PROMPT = (
    "Answer the question about the shop database. Use the run_sql tool to query it. "
    "End with a line like: Answer: <number>"
)
HANDWRITTEN_PROMPT = "\n".join(
    [
        STARTING_PROMPT,
        "",
        "House rules:",
        *(f"- {rule}" for rule in HOUSE_RULES.values()),
    ],
)


class ShopAdapter(GEPAAdapter[Question, Attempt, str]):
    """Tells GEPA how to run the agent and what the teacher sees about each attempt."""

    def __init__(self, client: OpenAI, connection: sqlite3.Connection) -> None:
        self.client = client
        self.connection = connection

    def evaluate(
        self,
        batch: list[Question],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[Attempt, str]:
        with ThreadPoolExecutor(CONCURRENCY) as executor:
            attempts = list(
                executor.map(
                    lambda question: run_agent(
                        self.client,
                        self.connection,
                        candidate["instructions"],
                        question,
                    ),
                    batch,
                ),
            )
        return EvaluationBatch(
            outputs=[attempt.response for attempt in attempts],
            scores=[attempt.score for attempt in attempts],
            trajectories=attempts if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[Attempt, str],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        del candidate
        records = [
            {
                "Question": attempt.question.text,
                "Agent steps": "\n".join(attempt.steps)
                or "The agent did not use the tool.",
                "Agent response": attempt.response,
                "Feedback": build_feedback(attempt),
            }
            for attempt in eval_batch.trajectories or []
        ]
        return dict.fromkeys(components_to_update, records)


def build_feedback(attempt: Attempt) -> str:
    if attempt.score:
        return "Correct."
    return (
        f"Wrong. The correct answer is {attempt.question.answer:.10g}. "
        f"A query that gives it: {attempt.question.sql}"
    )


def ask_teacher(client: OpenAI, prompt: str) -> str:
    completion = client.chat.completions.create(
        model="teacher",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=2048,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return completion.choices[0].message.content or ""


def compute_scores_by_rule_count(
    questions: list[Question],
    scores: list[float],
) -> dict[str, float]:
    """Average score overall and for questions needing 0, 1, 2 and 3 or more house rules."""
    groups = {"all": scores}
    for count, name in enumerate(["0 rules", "1 rule", "2 rules", "3+ rules"]):
        groups[name] = [
            score
            for question, score in zip(questions, scores, strict=True)
            if min(len(question.rules), 3) == count
        ]
    return {name: sum(group) / len(group) for name, group in groups.items() if group}


def main() -> None:
    client = OpenAI(base_url=MODEL_SERVER_URL, api_key="not-needed", timeout=1800)
    connection = build_database()
    splits = split_questions(build_questions(connection), SPLIT_SIZES)
    adapter = ShopAdapter(client, connection)

    result = gepa.optimize(
        seed_candidate={"instructions": STARTING_PROMPT},
        trainset=splits["train"],
        valset=splits["validation"],
        adapter=adapter,
        reflection_lm=lambda prompt: ask_teacher(client, str(prompt)),
        reflection_minibatch_size=6,
        max_metric_calls=MAX_ATTEMPTS,
        stop_callbacks=ScoreThresholdStopper(1.0),
        run_dir=str(OUTPUT_DIRECTORY / "gepa"),
    )
    logger.info(f"Attempts used: {result.total_metric_calls}")
    logger.info(f"Validation score of each prompt: {result.val_aggregate_scores}")

    prompts = {
        "starting": STARTING_PROMPT,
        "gepa": result.candidates[result.best_idx]["instructions"],
        "handwritten": HANDWRITTEN_PROMPT,
    }
    report = {}
    for name, prompt in prompts.items():
        scores = adapter.evaluate(splits["test"], {"instructions": prompt}).scores
        report[name] = compute_scores_by_rule_count(splits["test"], scores)
        logger.info(f"Test score of the {name} prompt: {report[name]}")

    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    (OUTPUT_DIRECTORY / "best-prompt.md").write_text(prompts["gepa"] + "\n")
    (OUTPUT_DIRECTORY / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    main()
