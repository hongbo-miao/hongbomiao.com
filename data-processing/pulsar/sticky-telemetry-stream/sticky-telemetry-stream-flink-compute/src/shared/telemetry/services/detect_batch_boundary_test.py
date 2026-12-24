from unittest.mock import Mock

from shared.telemetry.services.detect_batch_boundary import DetectBatchBoundary


class TestDetectBatchBoundary:
    def test_emits_result_when_batch_is_full(self) -> None:
        detect_batch_boundary = DetectBatchBoundary(
            batch_size=2,
            pulsar_service_url="pulsar://localhost:6650",
            output_topic="batch-results",
        )
        buffer_state = Mock()
        buffer_state.value.return_value = None
        buffer_state.update = lambda value: setattr(
            buffer_state.value,
            "return_value",
            value,
        )
        detect_batch_boundary.buffer_state = buffer_state
        detect_batch_boundary.batch_count_state = Mock()
        detect_batch_boundary.batch_count_state.value.return_value = None
        detect_batch_boundary.pulsar_producer = Mock()

        first = list(
            detect_batch_boundary.process_element(("publisher-1", 1, 20.0), Mock()),
        )
        second = list(
            detect_batch_boundary.process_element(("publisher-1", 2, 30.0), Mock()),
        )

        assert first == []
        assert len(second) == 1
        detect_batch_boundary.pulsar_producer.send.assert_called_once()
        batch_result = detect_batch_boundary.pulsar_producer.send.call_args.args[0]
        assert batch_result.sample_count == 2
        assert batch_result.temperature_average == 25.0
