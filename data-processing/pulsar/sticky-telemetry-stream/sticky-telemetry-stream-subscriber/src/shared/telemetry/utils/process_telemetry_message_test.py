from unittest.mock import Mock

import pulsar
import pytest
from pulsar.schema import AvroSchema
from shared.telemetry.utils.process_telemetry_message import process_telemetry_message
from sticky_telemetry_stream_schema.telemetry_record import TelemetryRecord


class TestProcessTelemetryMessage:
    def test_decodes_avro_message(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level("INFO")
        schema = AvroSchema(TelemetryRecord)
        payload = schema.encode(
            TelemetryRecord(
                publisher_id="publisher-1",
                timestamp_ns=1,
                temperature_c=21.5,
                humidity_pct=40.0,
            ),
        )
        message = Mock(spec=pulsar.Message)
        message.partition_key.return_value = "publisher-1"
        message.value.return_value = schema.decode(payload)

        assert process_telemetry_message(message, "subscriber-1")
        assert "'temperature_c': 21.5" in caplog.text
