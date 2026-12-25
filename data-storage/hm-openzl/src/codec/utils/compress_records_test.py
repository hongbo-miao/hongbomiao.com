import numpy as np
import pytest
from codec.utils.compress_records import compress_records
from codec.utils.create_compressor import create_compressor
from codec.utils.decompress_records import decompress_records


class TestCompressRecords:
    @pytest.mark.parametrize(
        "compression_level",
        [1, 7],
    )
    def test_restores_extreme_values(self, compression_level: int) -> None:
        dtype = np.dtype([("signed", "<i8"), ("small", "<i2"), ("unsigned", "<u4")])
        records = np.array(
            [(-(2**63), -(2**15), 0), (2**63 - 1, 2**15 - 1, 2**32 - 1), (0, -1, 1)],
            dtype=dtype,
        )

        compressed = compress_records(records, create_compressor(compression_level))
        restored = decompress_records(compressed, dtype)

        assert restored.dtype == dtype
        assert np.array_equal(restored, records)
