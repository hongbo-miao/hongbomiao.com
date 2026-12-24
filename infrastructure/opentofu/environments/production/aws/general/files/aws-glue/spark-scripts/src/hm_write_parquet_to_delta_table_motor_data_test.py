import importlib
import sys
from unittest.mock import MagicMock

import pytest


class TestHmWriteParquetToDeltaTableMotorData:
    def test_writes_delta_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        context = MagicMock()
        for name, module in {
            "awsglue": MagicMock(),
            "awsglue.context": context,
            "awsglue.job": MagicMock(),
            "awsglue.utils": MagicMock(),
            "pyspark.context": MagicMock(),
        }.items():
            monkeypatch.setitem(sys.modules, name, module)
        dynamic_frame = context.GlueContext.return_value.create_dynamic_frame
        df = dynamic_frame.from_options.return_value.toDF.return_value
        df.isEmpty.return_value = False

        importlib.import_module("hm_write_parquet_to_delta_table_motor_data")

        df.write.format.assert_called_once_with("delta")
        writer = df.write.format.return_value.options.return_value
        writer.partitionBy.assert_called_once_with("_event_id")
        writer.partitionBy.return_value.mode.assert_called_once_with("overwrite")
        writer.partitionBy.return_value.mode.return_value.save.assert_called_once()
