import asyncio
import time

import httpx
from benchmark.types.benchmark_result import BenchmarkResult
from benchmark.types.generation import Generation

REQUEST_TIMEOUT_S = 600


async def generate(
    client: httpx.AsyncClient,
    input_ids: list[int],
    max_new_tokens: int,
) -> Generation:
    response = await client.post(
        "/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
        },
    )
    response.raise_for_status()
    body = response.json()
    output_ids = body["output_ids"]
    return Generation(
        output_ids=output_ids,
        # Without a draft model, every token takes one pass
        target_pass_count=body["meta_info"].get("spec_verify_ct") or len(output_ids),
    )


async def run_benchmark(
    client: httpx.AsyncClient,
    prompts: list[list[int]],
    concurrency: int,
    max_new_tokens: int,
) -> BenchmarkResult:
    response = await client.post("/flush_cache", params={"timeout": 30})
    response.raise_for_status()

    semaphore = asyncio.Semaphore(concurrency)

    async def generate_when_free(input_ids: list[int]) -> Generation:
        async with semaphore:
            return await generate(client, input_ids, max_new_tokens)

    start_time = time.perf_counter()
    generations = await asyncio.gather(*map(generate_when_free, prompts))
    duration_s = time.perf_counter() - start_time

    token_count = sum(len(generation.output_ids) for generation in generations)
    target_pass_count = sum(generation.target_pass_count for generation in generations)
    return BenchmarkResult(
        tokens_per_s=token_count / duration_s,
        tokens_per_target_pass=token_count / target_pass_count,
        outputs=[generation.output_ids for generation in generations],
    )
