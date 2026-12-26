from typing import Any, Protocol

from shared.services.transcript import Transcript


class Policy(Protocol):
    def next_turn(
        self,
        transcript: Transcript,
    ) -> tuple[str | None, list[dict[str, Any]]]: ...
