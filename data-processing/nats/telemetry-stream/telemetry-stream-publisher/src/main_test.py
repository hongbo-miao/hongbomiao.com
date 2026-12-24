import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from main import SENSOR_NAMES, TELEMETRY_SCHEMA, publish_telemetry_stream


class TestPublishTelemetryStream:
    def test_publishes_every_sensor(self) -> None:
        jetstream_context = Mock(publish=AsyncMock(side_effect=asyncio.CancelledError))

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(publish_telemetry_stream(jetstream_context, "telemetry.random"))

        subject, payload = jetstream_context.publish.call_args.args
        assert subject == "telemetry.random"
        with TELEMETRY_SCHEMA.Telemetry.from_bytes(payload) as telemetry:
            assert [entry.name for entry in telemetry.entries] == SENSOR_NAMES
