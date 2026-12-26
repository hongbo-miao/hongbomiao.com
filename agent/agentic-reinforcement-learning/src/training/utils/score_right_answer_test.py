from unittest.mock import MagicMock

from shop.shop_environment import ShopEnvironment
from training.utils.score_right_answer import score_right_answer


class TestScoreRightAnswer:
    def test_rewards_only_right_answers_from_a_query(self) -> None:
        environments = [ShopEnvironment() for _ in range(3)]
        environments[0].run_sql("SELECT 1")
        environments[1].run_sql("SELECT 1")
        replies = ["The price is $1,198.26.", "It is 19826.", "It is 1198.26."]
        log_metric = MagicMock()

        rewards = score_right_answer(
            completions=[
                [{"role": "assistant", "content": reply}] for reply in replies
            ],
            environments=environments,
            answer=[1198.26] * 3,
            log_metric=log_metric,
        )

        assert rewards == [1.0, 0.0, 0.0]
        log_metric.assert_called_once_with("read_notes", 0.0)
