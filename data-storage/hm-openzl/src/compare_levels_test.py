from compare_levels import compare_openzl_levels, compare_zstd_levels
from telemetry.utils.generate_telemetry_records import generate_telemetry_records


class TestCompareLevels:
    def test_openzl_is_smallest_at_level_7(self) -> None:
        records = generate_telemetry_records(20_000)

        openzl = compare_openzl_levels(records, [1, 7])
        zstd_records = compare_zstd_levels(records, [7], is_columnar=False)
        zstd_columns = compare_zstd_levels(records, [7], is_columnar=True)

        assert openzl[7].ratio > openzl[1].ratio
        assert openzl[7].ratio > zstd_columns[7].ratio > zstd_records[7].ratio
