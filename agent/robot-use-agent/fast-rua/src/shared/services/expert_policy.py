from typing import Any

from shared.constants.expert_cells import EXPERT_CELLS
from shared.services.transcript import Transcript
from shared.utils.qwen_tool_calls import tool_call


class ExpertPolicy:
    """A scripted baseline that sends fixed cells, for checking the harness without a model."""

    def __init__(self) -> None:
        self._cells = iter(EXPERT_CELLS)

    def next_turn(
        self,
        transcript: Transcript,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        return None, [
            tool_call(transcript.new_call_id(), "python", {"code": next(self._cells)}),
        ]
