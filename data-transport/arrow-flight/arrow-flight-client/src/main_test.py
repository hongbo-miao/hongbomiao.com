from collections.abc import Iterator

import main
import pyarrow as pa
import pytest
from pyarrow import flight

TABLE = pa.table(
    {"timestamp": [1], "current": [2.0], "voltage": [3.0], "temperature": [21.5]},
)


class FlightServer(flight.FlightServerBase):
    def list_flights(
        self,
        _context: flight.ServerCallContext,
        _criteria: bytes,
    ) -> Iterator[flight.FlightInfo]:
        yield self.get_flight_info(
            _context,
            flight.FlightDescriptor.for_path("data.parquet"),
        )

    def get_flight_info(
        self,
        _context: flight.ServerCallContext,
        descriptor: flight.FlightDescriptor,
    ) -> flight.FlightInfo:
        endpoint = flight.FlightEndpoint("data.parquet", [])
        return flight.FlightInfo(
            TABLE.schema,
            descriptor,
            [endpoint],
            TABLE.num_rows,
            TABLE.nbytes,
        )

    def do_get(
        self,
        _context: flight.ServerCallContext,
        _ticket: flight.Ticket,
    ) -> flight.RecordBatchStream:
        return flight.RecordBatchStream(TABLE)


class TestMain:
    def test_downloads_table_from_server(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")

        with FlightServer("grpc://localhost:50841"):
            main.main()

        assert "Total records: 1" in caplog.text
        assert "21.5" in caplog.text
