from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkResult:
    tokens_per_s: float
    tokens_per_target_pass: float
    outputs: list[list[int]]
