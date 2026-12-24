from unittest.mock import Mock

import pytest
from shared.telemetry.services import publish_telemetry_stream


class TestPublishTelemetryStream:
    def test_publishes_until_interrupted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        producer = Mock()
        monkeypatch.setattr(
            publish_telemetry_stream.time,
            "sleep",
            Mock(side_effect=[None, KeyboardInterrupt]),
        )

        sample_count = publish_telemetry_stream.publish_telemetry_stream(
            producer=producer,
            publisher_id="publisher-1",
            publish_interval_s=1.0,
        )

        assert sample_count == 2
        assert producer.send_async.call_count == 2
        telemetry = producer.send_async.call_args.args[0]
        assert telemetry.publisher_id == "publisher-1"
        assert telemetry.temperature_c == 1.0
