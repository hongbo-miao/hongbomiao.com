from dataclasses import dataclass


@dataclass(frozen=True)
class Generation:
    output_ids: list[int]
    target_pass_count: int
