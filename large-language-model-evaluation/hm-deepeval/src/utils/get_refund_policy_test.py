import os

from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from pydantic import BaseModel
from utils.get_refund_policy import get_refund_policy


class StubJudge(DeepEvalBaseLLM):
    def load_model(self) -> "StubJudge":
        return self

    def get_model_name(self) -> str:
        return "stub-judge"

    def generate(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        if "steps" in schema.model_fields:
            return schema(steps=["Compare the refund periods"])
        is_correct = "You have 30 days to get a full refund" in prompt
        return schema(reason="Compared the refund periods", score=10 * is_correct)

    async def a_generate(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        return self.generate(prompt, schema)


class TestGetRefundPolicy:
    def test_answer_is_correct(self) -> None:
        # Use the real judge when an API key is set
        judge = None if os.getenv("OPENAI_API_KEY") else StubJudge()
        correctness_metric = GEval(
            name="Correctness",
            criteria="Determine if the 'actual output' is correct based on the 'expected output'.",
            evaluation_params=[
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            threshold=0.5,
        )
        question = "What if these shoes don't fit?"
        test_case = LLMTestCase(
            retrieval_context=[
                "All customers are eligible for a 30 day full refund at no extra costs.",
            ],
            input=question,
            actual_output=get_refund_policy(question, refund_day_number=30),
            expected_output="We offer a 30-day full refund at no extra costs.",
        )
        assert_test(test_case, [correctness_metric])
