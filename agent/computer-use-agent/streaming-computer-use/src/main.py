import logging
from dataclasses import replace
from pathlib import Path
from statistics import median

from shared.services.run_steps import run_steps
from shared.services.vision_model import VisionModel
from shared.types.agent_config import AgentConfig
from shared.types.step_timing import StepTiming

logger = logging.getLogger(__name__)

MODEL_ID = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
SYSTEM_PROMPT_PATH = Path(__file__).parent / "prompts" / "computer_use_system.md"
STEP_COUNT = 20
SEED = 0

SCREENSHOT_LOOP = AgentConfig(
    name="Screenshot loop",
    # OSWorld's default pause after an action
    pause_s=2.0,
    is_streaming=False,
    is_prompt_reused=False,
    is_answer_short=False,
    picture_scale=1,
)
NO_PAUSE = replace(SCREENSHOT_LOOP, name="+ No fixed pause", pause_s=0)
LIVE_STREAM = replace(NO_PAUSE, name="+ Live stream", is_streaming=True)
REUSED_PROMPT = replace(LIVE_STREAM, name="+ Reused prompt", is_prompt_reused=True)
SHORT_ANSWER = replace(REUSED_PROMPT, name="+ Short answer", is_answer_short=True)
SMALLER_PICTURE = replace(SHORT_ANSWER, name="+ Half-size picture", picture_scale=0.5)
CONFIGS = [
    SCREENSHOT_LOOP,
    NO_PAUSE,
    LIVE_STREAM,
    REUSED_PROMPT,
    SHORT_ANSWER,
    SMALLER_PICTURE,
]


def format_row(name: str, timings: list[StepTiming], baseline_s: float) -> str:
    stages = [
        [timing.pause_s for timing in timings],
        [timing.picture_s for timing in timings],
        [timing.vision_s for timing in timings],
        [timing.prompt_s for timing in timings],
        [timing.answer_s for timing in timings],
        [timing.total_s for timing in timings],
    ]
    cells = [f"{median(stage) * 1000:.0f} ms" for stage in stages]
    speedup = baseline_s / median(stages[-1])
    hit_count = sum(timing.is_hit for timing in timings)
    return " | ".join(
        [f"| {name}", *cells, f"{speedup:.1f}x", f"{hit_count}/{len(timings)} |"],
    )


def main() -> None:
    model = VisionModel(MODEL_ID, SYSTEM_PROMPT_PATH.read_text())
    rows = [
        "| | Pause | Get picture | Look at picture | Read prompt | Write answer | Total | Speedup | Hits |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    baseline_s = 0.0
    for config in CONFIGS:
        logger.info("Running: %s", config.name)
        timings = run_steps(config, model, STEP_COUNT, SEED)
        baseline_s = baseline_s or median(timing.total_s for timing in timings)
        rows.append(format_row(config.name, timings, baseline_s))
    logger.info("Median of %d steps:\n%s", STEP_COUNT, "\n".join(rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
