import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from main import TELEMETRY_SCHEMA, process_telemetry_message


class TestProcessTelemetryMessage:
    def test_decodes_and_acknowledges_message(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        telemetry = TELEMETRY_SCHEMA.Telemetry.new_message(
            timestamp="2026-01-01T00:00:00+00:00",
            entries=[
                {"name": "temperature_c", "data": {"value": 21.5}},
                {"name": "humidity_pct", "data": {"missing": None}},
            ],
        )
        message = Mock(
            subject="telemetry.random",
            data=telemetry.to_bytes(),
            ack=AsyncMock(),
            nak=AsyncMock(),
        )

        asyncio.run(process_telemetry_message(message))

        assert "{'temperature_c': 21.5, 'humidity_pct': None}" in caplog.text
        message.ack.assert_awaited_once()
        message.nak.assert_not_awaited()
