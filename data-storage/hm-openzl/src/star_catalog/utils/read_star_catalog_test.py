import bz2
from pathlib import Path

import numpy as np
from star_catalog.utils.read_star_catalog import (
    HEADER_SIZE_BYTES,
    STAR_DTYPE,
    read_star_catalog,
)


class TestReadStarCatalog:
    def test_skips_header(self, tmp_path: Path) -> None:
        stars = np.array([(1, 2, 3, -4, 5, 6), (7, 8, 9, 10, 11, 12)], STAR_DTYPE)
        path = tmp_path / "sao.bz2"
        path.write_bytes(bz2.compress(bytes(HEADER_SIZE_BYTES) + stars.tobytes()))

        assert np.array_equal(read_star_catalog(path), stars)
