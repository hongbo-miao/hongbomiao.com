import time
from collections.abc import Callable

import numpy as np
from codec.types.compression_result import CompressionResult


def measure_compression(
    records: np.ndarray,
    compress: Callable[[np.ndarray], bytes],
    decompress: Callable[[bytes], np.ndarray],
    run_count: int = 3,
) -> CompressionResult:
    compressed = b""
    compress_times_s: list[float] = []
    decompress_times_s: list[float] = []
    for _ in range(run_count):
        start_time = time.perf_counter()
        compressed = compress(records)
        compressed_time = time.perf_counter()
        restored = decompress(compressed)
        restored_time = time.perf_counter()

        if restored.tobytes() != records.tobytes():
            msg = "The restored records do not match the original records"
            raise ValueError(msg)
        compress_times_s.append(compressed_time - start_time)
        decompress_times_s.append(restored_time - compressed_time)

    original_size_mb = records.nbytes / 1_000_000
    return CompressionResult(
        size_mb=len(compressed) / 1_000_000,
        ratio=records.nbytes / len(compressed),
        compress_mb_per_s=original_size_mb / min(compress_times_s),
        decompress_mb_per_s=original_size_mb / min(decompress_times_s),
    )
