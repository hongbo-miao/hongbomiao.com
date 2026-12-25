import sys
from collections.abc import Sequence


def build_server_command(
    model: str,
    port: int,
    speculative_arguments: Sequence[str],
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "sglang.launch_server",
        f"--model-path={model}",
        "--trust-remote-code",
        "--host=127.0.0.1",
        f"--port={port}",
        "--context-length=8192",
        "--log-level=warning",
        # https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
        "--no-ple-offload-embedding",
        "--mem-fraction-static=0.85",
        "--chunked-prefill-size=8192",
        "--qsa-indexer-dtype=fp8_e4m3",
        "--linear-attn-prefill-backend=flashinfer",
        "--linear-attn-decode-backend=flashinfer",
        "--mamba-ssm-dtype=bfloat16",
        *speculative_arguments,
    ]
