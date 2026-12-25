import time

from shared.constants.answer_formats import (
    LONG_ANSWER_INSTRUCTION,
    SHORT_ANSWER_INSTRUCTION,
)
from shared.services.board import SCREEN_HEIGHT, SCREEN_WIDTH, Board
from shared.services.screen_stream import ScreenStream
from shared.services.vision_model import VisionModel
from shared.types.agent_config import AgentConfig
from shared.types.step_timing import StepTiming
from shared.utils.parse_click import parse_click
from shared.utils.send_as_png import send_as_png

FRAMES_PER_SECOND = 30


def run_step(
    config: AgentConfig,
    model: VisionModel,
    board: Board,
    stream: ScreenStream,
    target_appeared_at: float,
) -> StepTiming:
    time.sleep(config.pause_s)
    pause_ended_at = time.perf_counter()
    if config.is_streaming:
        image = stream.wait_for_frame_after(target_appeared_at).image
    else:
        image = send_as_png(board.draw())
    if config.picture_scale != 1:
        image = image.resize(
            (
                int(SCREEN_WIDTH * config.picture_scale),
                int(SCREEN_HEIGHT * config.picture_scale),
            ),
        )
    picture_ended_at = time.perf_counter()

    answer = model.answer(
        image,
        SHORT_ANSWER_INSTRUCTION if config.is_answer_short else LONG_ANSWER_INSTRUCTION,
        is_prompt_reused=config.is_prompt_reused,
    )
    position = parse_click(answer.text, SCREEN_WIDTH, SCREEN_HEIGHT)
    # A click outside the screen counts as a miss
    is_hit = board.click(*(position or (-1, -1)))
    return StepTiming(
        pause_s=pause_ended_at - target_appeared_at,
        picture_s=picture_ended_at - pause_ended_at,
        vision_s=answer.vision_s,
        prompt_s=answer.prompt_s,
        answer_s=answer.answer_s,
        total_s=time.perf_counter() - target_appeared_at,
        is_hit=is_hit,
    )


def run_steps(
    config: AgentConfig,
    model: VisionModel,
    step_count: int,
    seed: int,
) -> list[StepTiming]:
    board = Board(seed)
    with ScreenStream(board, FRAMES_PER_SECOND) as stream:
        # The first step warms up the model and is not counted
        timings = [
            run_step(config, model, board, stream, time.perf_counter())
            for _ in range(step_count + 1)
        ]
    return timings[1:]
