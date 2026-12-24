import importlib
import sys
from unittest.mock import MagicMock

import pytest


class TestValidateTelemetryProtobuf:
    def test_accepts_only_complete_telemetry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pb_record = MagicMock(
            publisher_id="publisher-1",
            timestamp_ns=1,
            temperature_c=21.5,
        )
        pb_record.HasField.side_effect = lambda name: name == "temperature_c"
        monkeypatch.setitem(
            sys.modules,
            "shared.telemetry.proto.telemetry_record_pb2",
            MagicMock(TelemetryRecord=lambda: pb_record),
        )
        validate_telemetry_protobuf = importlib.import_module(
            "shared.telemetry.utils.validate_telemetry_protobuf",
        ).validate_telemetry_protobuf

        telemetry_record = validate_telemetry_protobuf(b"")

        assert telemetry_record is not None
        assert telemetry_record.publisher_id == "publisher-1"
        assert telemetry_record.temperature_c == 21.5
        assert telemetry_record.humidity_pct is None

        pb_record.publisher_id = ""
        assert validate_telemetry_protobuf(b"") is None

        pb_record.publisher_id = "publisher-1"
        pb_record.timestamp_ns = 0
        assert validate_telemetry_protobuf(b"") is None
