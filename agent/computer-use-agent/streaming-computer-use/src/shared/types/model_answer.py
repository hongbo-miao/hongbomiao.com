from dataclasses import dataclass


@dataclass(frozen=True)
class ModelAnswer:
    text: str
    vision_s: float
    prompt_s: float
    answer_s: float
    prompt_token_count: int
    answer_token_count: int
