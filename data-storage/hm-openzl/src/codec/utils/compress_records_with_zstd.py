import numpy as np
import zstandard


def compress_records_with_zstd(
    records: np.ndarray,
    compression_level: int,
    *,
    is_columnar: bool = False,
) -> bytes:
    data = (
        b"".join(records[name].tobytes() for name in records.dtype.names)
        if is_columnar
        else records.tobytes()
    )
    return zstandard.compress(data, compression_level)
