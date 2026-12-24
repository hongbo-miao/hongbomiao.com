from unittest.mock import Mock

import pytest
from confluent_kafka import Message
from confluent_kafka.schema_registry import SchemaRegistryClient
from confluent_kafka.schema_registry.avro import AvroDeserializer, AvroSerializer
from confluent_kafka.serialization import MessageField, SerializationContext
from main import TELEMETRY_AVRO_SCHEMA
from shared.telemetry.utils.process_telemetry_message import process_telemetry_message


class TestProcessTelemetryMessage:
    def test_decodes_avro_message(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level("INFO")
        schema_registry_client = SchemaRegistryClient.new_client({"url": "mock://"})
        payload = AvroSerializer(schema_registry_client, TELEMETRY_AVRO_SCHEMA)(
            {
                "publisher_id": "publisher-1",
                "timestamp_ns": 1,
                "temperature_c": 21.5,
                "humidity_pct": 40.0,
            },
            SerializationContext("telemetry", MessageField.VALUE),
        )
        message = Mock(spec=Message)
        message.key.return_value = b"publisher-1"
        message.value.return_value = payload
        message.topic.return_value = "telemetry"
        message.partition.return_value = 0

        process_telemetry_message(
            message,
            "subscriber-1",
            AvroDeserializer(schema_registry_client, TELEMETRY_AVRO_SCHEMA),
        )

        assert "'publisher_id': 'publisher-1'" in caplog.text
        assert "'temperature_c': 21.5" in caplog.text
