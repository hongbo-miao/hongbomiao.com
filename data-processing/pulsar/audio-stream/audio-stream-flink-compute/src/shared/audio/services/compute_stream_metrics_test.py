from types import SimpleNamespace
from unittest.mock import Mock

import orjson
from shared.audio.services.compute_stream_metrics import ComputeStreamMetrics


class TestComputeStreamMetrics:
    def test_computes_window_metrics(self) -> None:
        compute_stream_metrics = ComputeStreamMetrics()
        compute_stream_metrics._pulsar_producer = Mock()  # noqa: SLF001
        context = Mock()
        context.window.return_value = SimpleNamespace(start=0, end=10_000)
        rows = [
            ("device-1", "hello", 1_000_000_000),
            ("device-1", "bye", 3_000_000_000),
        ]

        results = list(compute_stream_metrics.process("device-1", context, rows))

        metric = orjson.loads(results[0])
        assert metric["message_count"] == 2
        assert metric["message_rate_per_sec"] == 0.2
        assert metric["avg_length_chars"] == 4.0
        assert metric["avg_gap_ms"] == 2000.0
