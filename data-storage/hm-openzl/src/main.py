import logging
import time
from collections.abc import Callable

import numpy as np
import zstandard
from codec.utils.compress_records import compress_records
from codec.utils.create_compressor import create_compressor
from codec.utils.create_delta_compressor import create_delta_compressor
from codec.utils.decompress_records import decompress_records
from telemetry.utils.generate_telemetry_records import generate_telemetry_records

logger = logging.getLogger(__name__)

RECORD_COUNT = 1_000_000


def compare_compression(
    name: str,
    records: np.ndarray,
    compress: Callable[[np.ndarray], bytes],
    decompress: Callable[[bytes], np.ndarray],
) -> float:
    start_time = time.perf_counter()
    compressed = compress(records)
    compressed_time = time.perf_counter()
    restored = decompress(compressed)
    restored_time = time.perf_counter()

    if restored.tobytes() != records.tobytes():
        msg = f"{name} did not restore the original records"
        raise ValueError(msg)

    size_mb = records.nbytes / 1_000_000
    ratio = records.nbytes / len(compressed)
    logger.info(
        f"{name}: {len(compressed) / 1_000_000:.2f} MB, {ratio:.2f}x, "
        f"compress {size_mb / (compressed_time - start_time):.0f} MB/s, "
        f"decompress {size_mb / (restored_time - compressed_time):.0f} MB/s",
    )
    return ratio


def main(record_count: int = RECORD_COUNT) -> dict[str, float]:
    records = generate_telemetry_records(record_count)
    dtype = records.dtype
    logger.info(f"{record_count} records, {records.nbytes / 1_000_000:.2f} MB")

    delta_compressor = create_delta_compressor(compression_level=1)
    generic_compressor = create_compressor(compression_level=9)

    def decompress_openzl(compressed: bytes) -> np.ndarray:
        return decompress_records(compressed, dtype)

    return {
        "zstd": compare_compression(
            "zstd, level 3",
            records,
            lambda records: zstandard.compress(records.tobytes(), 3),
            lambda compressed: np.frombuffer(zstandard.decompress(compressed), dtype),
        ),
        "openzl_delta": compare_compression(
            "OpenZL, delta graph, level 1",
            records,
            lambda records: compress_records(records, delta_compressor),
            decompress_openzl,
        ),
        "openzl_generic": compare_compression(
            "OpenZL, generic graph, level 9",
            records,
            lambda records: compress_records(records, generic_compressor),
            decompress_openzl,
        ),
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
