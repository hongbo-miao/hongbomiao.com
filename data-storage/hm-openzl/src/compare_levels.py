import logging
from collections.abc import Iterable
from functools import partial

import numpy as np
from codec.types.compression_result import CompressionResult
from codec.utils.compress_records import compress_records
from codec.utils.compress_records_with_zstd import compress_records_with_zstd
from codec.utils.create_compressor import create_compressor
from codec.utils.decompress_records import decompress_records
from codec.utils.decompress_records_with_zstd import decompress_records_with_zstd
from codec.utils.measure_compression import measure_compression
from telemetry.utils.generate_telemetry_records import generate_telemetry_records

logger = logging.getLogger(__name__)

RECORD_COUNT = 1_000_000
OPENZL_LEVELS = range(1, 8)
ZSTD_LEVELS = range(1, 23)


def format_result(result: CompressionResult) -> str:
    return (
        f"{result.size_mb:.2f} ({result.ratio:.2f}x) | "
        f"{result.compress_mb_per_s:.0f} / {result.decompress_mb_per_s:.0f}"
    )


def compare_openzl_levels(
    records: np.ndarray,
    levels: Iterable[int] = OPENZL_LEVELS,
) -> dict[int, CompressionResult]:
    results: dict[int, CompressionResult] = {}
    for level in levels:
        results[level] = measure_compression(
            records,
            partial(compress_records, compressor=create_compressor(level)),
            partial(decompress_records, dtype=records.dtype),
        )
        logger.info(f"| {level} | {format_result(results[level])} |")
    return results


def compare_zstd_levels(
    records: np.ndarray,
    levels: Iterable[int] = ZSTD_LEVELS,
    *,
    is_columnar: bool,
) -> dict[int, CompressionResult]:
    results: dict[int, CompressionResult] = {}
    for level in levels:
        results[level] = measure_compression(
            records,
            partial(
                compress_records_with_zstd,
                compression_level=level,
                is_columnar=is_columnar,
            ),
            partial(
                decompress_records_with_zstd,
                dtype=records.dtype,
                is_columnar=is_columnar,
            ),
        )
        logger.info(f"| {level} | {format_result(results[level])} |")
    return results


def main() -> None:
    records = generate_telemetry_records(RECORD_COUNT)
    logger.info("OpenZL")
    compare_openzl_levels(records)
    logger.info("zstd, records")
    compare_zstd_levels(records, is_columnar=False)
    logger.info("zstd, columns")
    compare_zstd_levels(records, is_columnar=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
