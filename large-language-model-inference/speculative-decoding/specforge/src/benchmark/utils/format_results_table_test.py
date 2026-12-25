from benchmark.types.benchmark_result import BenchmarkResult
from benchmark.utils.format_results_table import format_results_table


class TestFormatResultsTable:
    def test_shows_speedup_over_baseline(self) -> None:
        table = format_results_table(
            {
                "No draft": {"Math": BenchmarkResult(100, 1, [])},
                "DFlash2 draft": {"Math": BenchmarkResult(250, 3, [])},
            },
            baseline_name="No draft",
        )

        assert table.splitlines() == [
            "| Workload | No draft | DFlash2 draft |",
            "| --- | --- | --- |",
            "| Math | 100 tokens/s (x1.00) | 250 tokens/s (x2.50) |",
        ]
