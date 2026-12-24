import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from shared.telemetry.services.publish_telemetry_stream import (
    TELEMETRY_SCHEMA,
    publish_telemetry_stream,
)


class TestPublishTelemetryStream:
    def test_publishes_telemetry_message(self) -> None:
        jetstream_context = Mock(publish=AsyncMock(side_effect=asyncio.CancelledError))

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(
                publish_telemetry_stream(
                    jetstream_context=jetstream_context,
                    subject="telemetry.publisher-1",
                    publisher_id="publisher-1",
                    publish_interval_s=0,
                ),
            )

        subject, payload = jetstream_context.publish.call_args.args
        assert subject == "telemetry.publisher-1"
        with TELEMETRY_SCHEMA.Telemetry.from_bytes(payload) as telemetry:
            assert telemetry.timestampNs > 0
            assert telemetry.temperatureC == 0.0
