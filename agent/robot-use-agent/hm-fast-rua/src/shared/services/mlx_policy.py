import time
from typing import Any

from shared.constants.python_tool import PYTHON_TOOL
from shared.services.transcript import Transcript
from shared.utils.qwen_tool_calls import parse_qwen_tool_calls, tool_call

FAST_RUA_4B = "Haodong082399/Fast-RUA-4B-SFT"


class MlxPolicy:
    """Fast-RUA's checkpoint on Apple silicon with mlx-vlm, thinking off as Fast-RUA serves it."""

    def __init__(
        self,
        model_id: str = FAST_RUA_4B,
        temperature: float = 1.0,
        top_p: float = 0.95,
        seed: int = 0,
    ) -> None:
        import mlx.core as mx  # noqa: PLC0415 - Apple-only
        from mlx_vlm import generate, load  # noqa: PLC0415

        mx.random.seed(seed)
        self._generate = generate
        self.model, self.processor = load(model_id)
        self.temperature = temperature
        self.top_p = top_p
        self.decisions: list[dict[str, Any]] = []  # timing and tokens, for result.json

    def next_turn(
        self,
        transcript: Transcript,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        messages, images = transcript.for_mlx()
        prompt = self.processor.apply_chat_template(
            messages,
            tools=[PYTHON_TOOL],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        started = time.monotonic()
        output = self._generate(
            self.model,
            self.processor,
            prompt,
            image=images or None,
            max_tokens=1536,
            temperature=self.temperature,
            top_p=self.top_p,
            verbose=False,
        )
        self.decisions.append(
            {
                "seconds": round(time.monotonic() - started, 2),
                "prompt_tokens": output.prompt_tokens,
                "generated_tokens": output.generation_tokens,
                "prompt_tokens_per_s": round(output.prompt_tps),
                "generated_tokens_per_s": round(output.generation_tps, 1),
            },
        )
        content, calls = parse_qwen_tool_calls(output.text)
        return content, [
            tool_call(transcript.new_call_id(), name, arguments)
            for name, arguments in calls
        ]
