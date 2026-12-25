import logging

import numpy as np
from codec.types.compression_result import CompressionResult
from codec.utils.compress_records import compress_records
from codec.utils.compress_records_with_zstd import compress_records_with_zstd
from codec.utils.create_compressor import create_compressor
from codec.utils.create_delta_compressor import create_delta_compressor
from codec.utils.decompress_records import decompress_records
from codec.utils.decompress_records_with_zstd import decompress_records_with_zstd
from codec.utils.measure_compression import measure_compression
from telemetry.utils.generate_telemetry_records import generate_telemetry_records

logger = logging.getLogger(__name__)

RECORD_COUNT = 1_000_000


def main(record_count: int = RECORD_COUNT) -> dict[str, CompressionResult]:
    records = generate_telemetry_records(record_count)
    dtype = records.dtype
    logger.info(f"{record_count} records, {records.nbytes / 1_000_000:.2f} MB")

    delta_compressor = create_delta_compressor(compression_level=1)
    generic_compressor = create_compressor(compression_level=7)

    def decompress_openzl(compressed: bytes) -> np.ndarray:
        return decompress_records(compressed, dtype)

    results = {
        "zstd, level 3": measure_compression(
            records,
            lambda records: compress_records_with_zstd(records, 3),
            lambda compressed: decompress_records_with_zstd(compressed, dtype),
        ),
        "OpenZL, delta graph, level 1": measure_compression(
            records,
            lambda records: compress_records(records, delta_compressor),
            decompress_openzl,
        ),
        "OpenZL, generic graph, level 7": measure_compression(
            records,
            lambda records: compress_records(records, generic_compressor),
            decompress_openzl,
        ),
    }
    for name, result in results.items():
        logger.info(
            f"{name}: {result.size_mb:.2f} MB, {result.ratio:.2f}x, "
            f"compress {result.compress_mb_per_s:.0f} MB/s, "
            f"decompress {result.decompress_mb_per_s:.0f} MB/s",
        )
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
