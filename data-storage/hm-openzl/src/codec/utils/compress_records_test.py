import numpy as np
import openzl.ext as zl
import pytest
from codec.utils.compress_records import compress_records
from codec.utils.create_compressor import create_compressor
from codec.utils.create_delta_compressor import create_delta_compressor
from codec.utils.decompress_records import decompress_records


class TestCompressRecords:
    @pytest.mark.parametrize(
        "compressor",
        [create_compressor(9), create_delta_compressor(1)],
        ids=["generic", "delta"],
    )
    def test_restores_extreme_values(self, compressor: zl.Compressor) -> None:
        dtype = np.dtype([("signed", "<i8"), ("small", "<i2"), ("unsigned", "<u4")])
        records = np.array(
            [(-(2**63), -(2**15), 0), (2**63 - 1, 2**15 - 1, 2**32 - 1), (0, -1, 1)],
            dtype=dtype,
        )

        restored = decompress_records(compress_records(records, compressor), dtype)

        assert restored.dtype == dtype
        assert np.array_equal(restored, records)
