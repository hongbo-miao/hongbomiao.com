from dataclasses import dataclass


@dataclass(frozen=True)
class StepTiming:
    """Seconds from a new target appearing to the click, split by where they went."""

    pause_s: float
    picture_s: float
    vision_s: float
    prompt_s: float
    answer_s: float
    total_s: float
    is_hit: bool
