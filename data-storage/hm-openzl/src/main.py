import logging
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import numpy as np
from codec.types.compression_result import CompressionResult
from codec.utils.compress_records import compress_records
from codec.utils.compress_records_with_zstd import compress_records_with_zstd
from codec.utils.create_compressor import create_compressor
from codec.utils.decompress_records import decompress_records
from codec.utils.decompress_records_with_zstd import decompress_records_with_zstd
from codec.utils.measure_compression import measure_compression
from star_catalog.utils.read_star_catalog import read_star_catalog

logger = logging.getLogger(__name__)

STAR_CATALOG_PATH = Path("data/sao.bz2")
OPENZL_LEVELS = range(1, 8)
ZSTD_LEVELS = range(1, 23)

type Codec = tuple[Callable[[np.ndarray], bytes], Callable[[bytes], np.ndarray]]


def main(
    records: np.ndarray,
    openzl_levels: Sequence[int] = OPENZL_LEVELS,
    zstd_levels: Sequence[int] = ZSTD_LEVELS,
) -> dict[str, CompressionResult]:
    dtype = records.dtype
    logger.info(f"{len(records)} records, {records.nbytes / 1_000_000:.2f} MB")

    codecs: dict[str, Codec] = {
        f"OpenZL, level {level}": (
            partial(compress_records, compressor=create_compressor(level)),
            partial(decompress_records, dtype=dtype),
        )
        for level in openzl_levels
    }
    for layout, is_columnar in (("records", False), ("columns", True)):
        for level in zstd_levels:
            codecs[f"zstd, {layout}, level {level}"] = (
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

    results: dict[str, CompressionResult] = {}
    for name, (compress, decompress) in codecs.items():
        result = measure_compression(records, compress, decompress)
        logger.info(
            f"{name}: {result.size_mb:.2f} MB, {result.ratio:.2f}x, "
            f"compress {result.compress_mb_per_s:.0f} MB/s, "
            f"decompress {result.decompress_mb_per_s:.0f} MB/s",
        )
        results[name] = result
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main(read_star_catalog(STAR_CATALOG_PATH))
