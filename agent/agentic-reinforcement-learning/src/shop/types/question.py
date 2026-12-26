from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    text: str
    answer: float
    needs_notes: bool
