import logging
from collections.abc import Iterable
from functools import partial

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
LEVELS = range(1, 23)


def format_result(result: CompressionResult) -> str:
    return (
        f"{result.size_mb:.2f} | {result.ratio:.2f}x | "
        f"{result.compress_mb_per_s:.0f} / {result.decompress_mb_per_s:.0f}"
    )


def compare_levels(
    record_count: int = RECORD_COUNT,
    levels: Iterable[int] = LEVELS,
) -> dict[int, list[CompressionResult]]:
    records = generate_telemetry_records(record_count)
    dtype = records.dtype
    results: dict[int, list[CompressionResult]] = {}
    for level in levels:
        zstd_results = [
            measure_compression(
                records,
                partial(
                    compress_records_with_zstd,
                    compression_level=level,
                    is_columnar=is_columnar,
                ),
                partial(
                    decompress_records_with_zstd,
                    dtype=dtype,
                    is_columnar=is_columnar,
                ),
            )
            for is_columnar in (False, True)
        ]
        openzl_result = measure_compression(
            records,
            partial(compress_records, compressor=create_compressor(level)),
            partial(decompress_records, dtype=dtype),
        )
        results[level] = [*zstd_results, openzl_result]
        row = " | ".join(format_result(result) for result in results[level])
        logger.info(f"| {level} | {row} |")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    compare_levels()
