import numpy as np
import openzl.ext as zl


def compress_records(records: np.ndarray, compressor: zl.Compressor) -> bytes:
    context = zl.CCtx()
    context.ref_compressor(compressor)
    # zl.Input does not keep its array alive, so hold the columns until compress returns
    columns = [np.ascontiguousarray(records[name]) for name in records.dtype.names]
    return context.compress(
        [zl.Input(zl.Type.Numeric, column) for column in columns],
    )
