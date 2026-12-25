import main


class TestMain:
    def test_openzl_is_smaller_than_zstd(self) -> None:
        results = main.main(record_count=20_000)

        zstd_ratio = results["zstd, level 3"].ratio
        assert results["OpenZL, delta graph, level 1"].ratio > zstd_ratio * 1.5
        assert results["OpenZL, generic graph, level 7"].ratio > zstd_ratio * 1.5
