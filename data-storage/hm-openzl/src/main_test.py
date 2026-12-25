import main


class TestMain:
    def test_openzl_is_smaller_than_zstd(self) -> None:
        results = main.main(
            record_count=20_000,
            openzl_levels=[1, 7],
            zstd_levels=[3],
        )

        zstd_ratio = results["zstd, columns, level 3"].ratio
        assert zstd_ratio > results["zstd, records, level 3"].ratio
        assert results["OpenZL, level 1"].ratio > zstd_ratio
        assert results["OpenZL, level 7"].ratio > results["OpenZL, level 1"].ratio
