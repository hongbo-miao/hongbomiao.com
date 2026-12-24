import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from shared.telemetry.utils.process_telemetry_message import (
    TELEMETRY_SCHEMA,
    process_telemetry_message,
)


class TestProcessTelemetryMessage:
    def test_decodes_and_acknowledges_message(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        telemetry = TELEMETRY_SCHEMA.Telemetry.new_message(
            timestampNs=1,
            temperatureC=21.5,
            humidityPct=40.0,
        )
        message = Mock(
            subject="telemetry.publisher-1.0",
            data=telemetry.to_bytes(),
            ack=AsyncMock(),
            nak=AsyncMock(),
        )

        asyncio.run(process_telemetry_message(message, "subscriber-1"))

        assert "'publisher_id': 'publisher-1'" in caplog.text
        assert "'temperature_c': 21.5" in caplog.text
        message.ack.assert_awaited_once()
        message.nak.assert_not_awaited()
