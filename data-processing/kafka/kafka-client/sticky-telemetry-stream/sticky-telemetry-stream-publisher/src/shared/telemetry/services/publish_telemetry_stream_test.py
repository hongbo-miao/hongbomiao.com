import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from confluent_kafka.schema_registry import SchemaRegistryClient
from confluent_kafka.schema_registry.avro import AvroDeserializer, AvroSerializer
from confluent_kafka.serialization import MessageField, SerializationContext
from main import TELEMETRY_AVRO_SCHEMA
from shared.telemetry.services.publish_telemetry_stream import (
    publish_telemetry_stream,
)


class TestPublishTelemetryStream:
    def test_publishes_avro_message(self) -> None:
        schema_registry_client = SchemaRegistryClient.new_client({"url": "mock://"})
        producer = Mock(produce=AsyncMock(side_effect=asyncio.CancelledError))

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(
                publish_telemetry_stream(
                    producer=producer,
                    topic="telemetry",
                    publisher_id="publisher-1",
                    publish_interval_s=0,
                    avro_serializer=AvroSerializer(
                        schema_registry_client,
                        TELEMETRY_AVRO_SCHEMA,
                    ),
                ),
            )

        message = producer.produce.call_args.kwargs
        telemetry = AvroDeserializer(schema_registry_client, TELEMETRY_AVRO_SCHEMA)(
            message["value"],
            SerializationContext("telemetry", MessageField.VALUE),
        )
        assert message["key"] == b"publisher-1"
        assert telemetry["publisher_id"] == "publisher-1"
        assert telemetry["temperature_c"] == 0.0
