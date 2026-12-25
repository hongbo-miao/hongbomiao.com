from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    name: str
    pause_s: float
    is_streaming: bool
    is_prompt_reused: bool
    is_answer_short: bool
    picture_scale: float
