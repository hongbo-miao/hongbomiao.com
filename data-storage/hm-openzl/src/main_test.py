import main


class TestMain:
    def test_openzl_is_smaller_than_zstd(self) -> None:
        ratios = main.main(record_count=20_000)

        assert ratios["openzl_delta"] > ratios["zstd"] * 1.5
        assert ratios["openzl_generic"] > ratios["zstd"] * 1.5
