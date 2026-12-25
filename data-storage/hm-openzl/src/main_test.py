import main
import numpy as np
from star_catalog.utils.read_star_catalog import STAR_DTYPE


class TestMain:
    def test_openzl_is_smaller_than_zstd(self) -> None:
        random_generator = np.random.default_rng(0)
        stars = np.empty(20_000, dtype=STAR_DTYPE)
        for name in STAR_DTYPE.names:
            stars[name] = np.cumsum(random_generator.integers(0, 3, len(stars)))

        results = main.main(stars, openzl_levels=[1, 7], zstd_levels=[3])

        zstd_ratio = results["zstd, columns, level 3"].ratio
        assert zstd_ratio > results["zstd, records, level 3"].ratio
        assert results["OpenZL, level 1"].ratio > zstd_ratio
        assert results["OpenZL, level 7"].ratio > zstd_ratio
