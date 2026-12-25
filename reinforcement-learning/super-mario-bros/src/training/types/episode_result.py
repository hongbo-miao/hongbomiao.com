from dataclasses import dataclass


@dataclass(frozen=True)
class EpisodeResult:
    step: int
    distance: int
    is_cleared: bool
