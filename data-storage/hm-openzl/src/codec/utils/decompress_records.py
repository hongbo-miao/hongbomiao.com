import numpy as np
import openzl.ext as zl


def decompress_records(compressed: bytes, dtype: np.dtype) -> np.ndarray:
    columns = zl.DCtx().decompress(compressed)
    records = np.empty(columns[0].num_elts, dtype=dtype)
    for name, column in zip(dtype.names, columns, strict=True):
        # OpenZL returns unsigned integers, so restore the original sign
        records[name] = column.content.as_nparray().view(dtype[name])
    return records
