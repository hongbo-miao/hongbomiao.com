import polars as pl
import pytest
from utils.standard_scaler import StandardScaler


class TestStandardScaler:
    def test_scales_to_zero_mean_and_unit_deviation(self) -> None:
        df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 7]})

        scaled_df = StandardScaler().fit(df).transform(df)

        assert scaled_df["a"].to_list() == [-1.0, 0.0, 1.0]
        assert scaled_df["b"].mean() == pytest.approx(0)
        assert scaled_df["b"].std() == pytest.approx(1)
