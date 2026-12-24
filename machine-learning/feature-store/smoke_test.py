from driver_features.example import driver_stats_fs


class TestSmoke:
    def test_feature_service_exposes_driver_stats(self) -> None:
        [projection] = driver_stats_fs.feature_view_projections

        assert projection.name == "driver_hourly_stats"
        assert [feature.name for feature in projection.features] == [
            "conv_rate",
            "acc_rate",
            "avg_daily_trips",
        ]
