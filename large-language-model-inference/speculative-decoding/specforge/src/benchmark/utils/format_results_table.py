from benchmark.types.benchmark_result import BenchmarkResult


def format_results_table(
    results: dict[str, dict[str, BenchmarkResult]],
    baseline_name: str,
) -> str:
    baseline = results[baseline_name]
    lines = [
        f"| Workload | {' | '.join(results)} |",
        f"| --- |{' --- |' * len(results)}",
    ]
    for workload, baseline_result in baseline.items():
        cells = [
            f"{result[workload].tokens_per_s:,.0f} tokens/s "
            f"(x{result[workload].tokens_per_s / baseline_result.tokens_per_s:.2f})"
            for result in results.values()
        ]
        lines.append(f"| {workload} | {' | '.join(cells)} |")
    return "\n".join(lines)
