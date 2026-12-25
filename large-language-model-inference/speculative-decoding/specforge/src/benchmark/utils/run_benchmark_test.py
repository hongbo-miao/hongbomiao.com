import asyncio
import json

import httpx
from benchmark.utils.run_benchmark import run_benchmark


def respond(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/flush_cache":
        return httpx.Response(200)
    input_ids = json.loads(request.content)["input_ids"]
    return httpx.Response(
        200,
        json={"output_ids": input_ids * 4, "meta_info": {"spec_verify_ct": 2}},
    )


class TestRunBenchmark:
    def test_counts_tokens_per_target_pass(self) -> None:
        async def run() -> None:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond),
                base_url="http://test",
            ) as client:
                result = await run_benchmark(
                    client,
                    prompts=[[1], [2, 3]],
                    concurrency=1,
                    max_new_tokens=8,
                )
            assert result.outputs == [[1] * 4, [2, 3] * 4]
            assert result.tokens_per_target_pass == 3
            assert result.tokens_per_s > 0

        asyncio.run(run())
