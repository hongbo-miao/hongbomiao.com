from unittest.mock import Mock

from main import create_partitioned_table_if_not_exists
from pyspark.sql import SparkSession


class TestCreatePartitionedTableIfNotExists:
    def test_creates_table_partitioned_by_hour(self) -> None:
        spark = Mock(spec=SparkSession)

        create_partitioned_table_if_not_exists(spark, "production.motor_db.motor_data")

        spark.sql.assert_called_once_with(
            "create table if not exists production.motor_db.motor_data "
            "(`_time` timestamp) using iceberg partitioned by (hours(_time))",
        )
