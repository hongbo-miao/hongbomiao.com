from pathlib import Path

import main
import pytest
from pyspark.sql import SparkSession


class TestMain:
    def test_shows_top_route(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        spark = SparkSession.builder.getOrCreate()
        spark.createDataFrame(
            [(1, 2), (1, 2), (2, 1)],
            ["PULocationID", "DOLocationID"],
        ).write.parquet(str(tmp_path / "trips.parquet"))
        (tmp_path / "zones.csv").write_text(
            "OBJECTID,LocationID,zone,borough\n"
            "1,1,Newark Airport,EWR\n"
            "2,2,Jamaica Bay,Queens\n",
        )

        main.main(str(tmp_path), ["trips.parquet"], "zones.csv")

        top_routes = capsys.readouterr().out.split("dolocation_borough")[1]
        top_route = next(line for line in top_routes.splitlines() if "Airport" in line)
        columns = [column.strip() for column in top_route.strip("|").split("|")]
        assert columns == [
            "1",
            "Newark Airport",
            "EWR",
            "2",
            "Jamaica Bay",
            "Queens",
            "2",
        ]
