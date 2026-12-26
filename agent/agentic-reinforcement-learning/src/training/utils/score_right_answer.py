from collections.abc import Callable
from typing import Any

from shop.shop_environment import ShopEnvironment
from training.utils.is_right_answer import is_right_answer


def score_right_answer(
    completions: list[list[dict[str, Any]]],
    environments: list[ShopEnvironment],
    answer: list[float],
    log_metric: Callable[[str, float], None],
    **_: Any,  # noqa: ANN401
) -> list[float]:
    """Give 1 for a right answer that comes from a query, so a lucky guess earns nothing."""
    log_metric(
        "read_notes",
        sum(e.has_read_notes for e in environments) / len(environments),
    )
    return [
        float(
            environment.has_queried
            and completion[-1]["role"] == "assistant"
            and is_right_answer(completion[-1].get("content") or "", expected),
        )
        for completion, environment, expected in zip(
            completions,
            environments,
            answer,
            strict=True,
        )
    ]
