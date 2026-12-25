import numpy as np
import zstandard


def decompress_records_with_zstd(
    compressed: bytes,
    dtype: np.dtype,
    *,
    is_columnar: bool = False,
) -> np.ndarray:
    data = zstandard.decompress(compressed)
    if not is_columnar:
        return np.frombuffer(data, dtype)

    record_count = len(data) // dtype.itemsize
    records = np.empty(record_count, dtype=dtype)
    offset = 0
    for name in dtype.names:
        column = np.frombuffer(data, dtype[name], count=record_count, offset=offset)
        records[name] = column
        offset += column.nbytes
    return records
