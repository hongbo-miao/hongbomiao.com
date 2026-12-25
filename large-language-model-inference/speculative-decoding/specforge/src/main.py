import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import httpx
from benchmark.types.benchmark_result import BenchmarkResult
from benchmark.utils.format_results_table import format_results_table
from benchmark.utils.load_prompts import WORKLOADS, load_prompts
from benchmark.utils.run_benchmark import REQUEST_TIMEOUT_S, run_benchmark
from server.utils.build_server_command import build_server_command
from server.utils.run_server import run_server
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

TARGET_MODEL = "RadixArk/Qwen4-35B-A3B-NVFP4"
DRAFT_MODEL = "RadixArk/Qwen4-35B-A3B-Dflash2"
PORT = 30000
PROMPT_COUNT = 80
MAX_NEW_TOKENS = 512
CONCURRENCIES = (1, 4, 16)
BASELINE_NAME = "No draft"
SPECULATIVE_ARGUMENTS: Mapping[str, Sequence[str]] = {
    BASELINE_NAME: (),
    "Built-in MTP": (
        "--speculative-algorithm=NEXTN",
        "--speculative-num-steps=3",
        "--speculative-eagle-topk=1",
        "--speculative-num-draft-tokens=4",
    ),
    "DFlash2 draft": (
        "--speculative-algorithm=DFLASH",
        f"--speculative-draft-model-path={DRAFT_MODEL}",
        "--speculative-dflash-block-size=8",
        "--speculative-draft-kv-cache-dtype=bf16",
        "--speculative-use-block-verification",
    ),
}


def load_tokenized_prompts() -> dict[str, list[list[int]]]:
    tokenizer: Any = AutoTokenizer.from_pretrained(
        TARGET_MODEL,
        trust_remote_code=True,
    )
    return {
        workload: [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
            )
            for prompt in load_prompts(workload, PROMPT_COUNT)
        ]
        for workload in WORKLOADS
    }


async def benchmark_server(
    server_url: str,
    prompts: Mapping[str, list[list[int]]],
    concurrencies: Iterable[int],
) -> dict[int, dict[str, BenchmarkResult]]:
    async with httpx.AsyncClient(
        base_url=server_url,
        timeout=REQUEST_TIMEOUT_S,
    ) as client:
        for concurrency in concurrencies:
            for workload_prompts in prompts.values():
                await run_benchmark(
                    client,
                    workload_prompts[:concurrency],
                    concurrency,
                    MAX_NEW_TOKENS,
                )
        return {
            concurrency: {
                workload: await run_benchmark(
                    client,
                    workload_prompts,
                    concurrency,
                    MAX_NEW_TOKENS,
                )
                for workload, workload_prompts in prompts.items()
            }
            for concurrency in concurrencies
        }


def main() -> None:
    prompts = load_tokenized_prompts()
    server_url = f"http://127.0.0.1:{PORT}"
    results: dict[int, dict[str, dict[str, BenchmarkResult]]] = {
        concurrency: {} for concurrency in CONCURRENCIES
    }
    for name, speculative_arguments in SPECULATIVE_ARGUMENTS.items():
        logger.info(f"Benchmarking: {name}")
        command = build_server_command(TARGET_MODEL, PORT, speculative_arguments)
        with run_server(command, server_url):
            server_results = asyncio.run(
                benchmark_server(server_url, prompts, CONCURRENCIES),
            )
        for concurrency, workload_results in server_results.items():
            results[concurrency][name] = workload_results
            baseline = results[concurrency][BASELINE_NAME]
            for workload, result in workload_results.items():
                same_output_count = sum(
                    output == baseline_output
                    for output, baseline_output in zip(
                        result.outputs,
                        baseline[workload].outputs,
                        strict=True,
                    )
                )
                logger.info(
                    f"{name}, {workload}, {concurrency} at once: "
                    f"{result.tokens_per_s:.1f} tokens/s, "
                    f"{result.tokens_per_target_pass:.2f} tokens per target pass, "
                    f"{same_output_count}/{len(result.outputs)} same as baseline",
                )

    for concurrency, concurrency_results in results.items():
        table = format_results_table(concurrency_results, BASELINE_NAME)
        logger.info(f"Requests at once: {concurrency}\n\n{table}\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    main()
