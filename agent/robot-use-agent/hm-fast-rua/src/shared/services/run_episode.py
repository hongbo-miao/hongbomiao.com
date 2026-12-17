"""
One episode, following Fast-RUA's runtime/episode.py.

The model replies with `python` cells; each result comes back with a `— step N of M · reply K of R`
footer. The episode ends on success, the step budget, finish, or the reply limit.
"""

import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

from PIL import Image
from shared.constants.episode import FINISHED_TEXT, NUDGE, NUDGES, PICTURES_PER_TURN
from shared.constants.python_tool import PICTURES_INTRO
from shared.services.code_kernel import CodeKernel
from shared.services.robot import Robot
from shared.services.simulator import Simulator
from shared.services.transcript import Transcript
from shared.types.policy import Policy
from shared.utils.prompt import system_prompt, task_card

logger = logging.getLogger(__name__)


def run_episode(
    simulator: Simulator,
    policy: Policy,
    run_dir: Path,
    max_turns: int = 30,
) -> dict[str, Any]:
    robot = Robot(simulator)
    kernel = CodeKernel(robot)
    transcript = Transcript(system_prompt())

    gif_frames: list[Image.Image] = []

    def record_gif_frame() -> None:
        if simulator.steps % 2 == 0:
            gif_frames.append(
                Image.fromarray(simulator.render_rgb("agentview")).resize((256, 256)),
            )

    simulator.on_step.append(record_gif_frame)

    card = task_card(simulator.instruction, simulator.max_steps, max_turns)
    start_pictures = [
        (f"{cam} at the start", Image.fromarray(simulator.render_rgb(cam)))
        for cam in ("agentview", "wrist")
    ]
    transcript.add_user(card, start_pictures)

    turns = 0
    nudges_left = NUDGES
    decision_seconds: list[float] = []
    end = None
    while end is None:
        started = time.monotonic()
        text, calls = policy.next_turn(transcript)
        decision_seconds.append(time.monotonic() - started)
        turns += 1
        transcript.add_assistant(text, calls)
        if text:
            logger.info(f"reply {turns}: {text}")

        if calls:
            _run_calls(calls, kernel, simulator, transcript, turns, max_turns)
        elif nudges_left > 0:
            nudges_left -= 1
            transcript.add_user(NUDGE)
        else:
            end = "no_tool_call"
        end = end or _end_reason(simulator, kernel, turns, max_turns)

    result = {
        "instruction": simulator.instruction,
        "success": simulator.outcome == "success",
        "end": end,
        "finish": kernel.finished,
        "steps_used": simulator.steps,
        "max_steps": simulator.max_steps,
        "turns": turns,
        "pictures": len(transcript.jpegs),
        "median_decision_s": round(statistics.median(decision_seconds), 2),
        "decisions": getattr(policy, "decisions", []),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    transcript.save(run_dir, result["success"])
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if gif_frames:
        gif_frames[0].save(
            run_dir / "episode.gif",
            save_all=True,
            append_images=gif_frames[1:],
            duration=60,
            loop=0,
        )
    return result


def _end_reason(
    simulator: Simulator,
    kernel: CodeKernel,
    turns: int,
    max_turns: int,
) -> str | None:
    if simulator.over:
        return "episode_over"
    if kernel.finished is not None:
        return "finish"
    if turns >= max_turns:
        return "turn_limit"
    return None


def _run_calls(
    calls: list[dict[str, Any]],
    kernel: CodeKernel,
    simulator: Simulator,
    transcript: Transcript,
    turn: int,
    max_turns: int,
) -> None:
    """Answer each call; the pictures they attached follow as one user message."""
    pictures: list[tuple[str, Image.Image]] = []
    for call in calls:
        answer, call_pictures = _answer(call, kernel, simulator, turn, max_turns)
        pictures.extend(call_pictures)
        transcript.add_tool_result(call["id"], answer)
        code = call["function"]["arguments"].get("code", "")
        logger.info(f"reply {turn} {call['id']}\n{code}\n--> {answer}")
    if pictures:
        transcript.add_user(PICTURES_INTRO, pictures[-PICTURES_PER_TURN:])


def _answer(
    call: dict[str, Any],
    kernel: CodeKernel,
    simulator: Simulator,
    turn: int,
    max_turns: int,
) -> tuple[str, list[tuple[str, Image.Image]]]:
    name = call["function"]["name"]
    arguments = call["function"]["arguments"]
    if kernel.finished is not None:
        return "Not run: finish was called earlier in this reply.", []
    if simulator.over:
        return "Not run: " + simulator.over_text(), []
    if name == "finish":
        kernel.finish(
            str(arguments.get("status", "")),
            str(arguments.get("summary", "")),
        )
        return FINISHED_TEXT, []
    if name != "python":
        return f"There is no tool named {name!r}; use python.", []
    code = arguments.get("code")
    if not isinstance(code, str) or not code.strip():
        return "python needs `code`: the Python source to run.", []

    cell = kernel.run(code)
    text = cell.text
    if len(text) > 16_000:
        text = f"{text[:10_000]}\n[... {len(text) - 16_000} characters cut ...]\n{text[-6_000:]}"
    text += f"\n— step {simulator.steps} of {simulator.max_steps} · reply {turn} of {max_turns}"
    if simulator.over:
        text += "\n" + simulator.over_text()
    elif kernel.finished is not None:
        text += "\n" + FINISHED_TEXT
    return text, cell.pictures
