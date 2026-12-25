from compare_levels import compare_levels


class TestCompareLevels:
    def test_openzl_is_smallest_at_level_7(self) -> None:
        results = compare_levels(record_count=20_000, levels=[1, 7])

        zstd_records, zstd_columns, openzl = results[7]
        assert openzl.ratio > zstd_columns.ratio > zstd_records.ratio
        assert openzl.ratio > results[1][2].ratio
