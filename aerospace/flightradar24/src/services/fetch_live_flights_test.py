from types import SimpleNamespace
from unittest.mock import Mock

from fr24sdk.client import Client
from fr24sdk.models.geographic import Boundary
from services.fetch_live_flights import fetch_live_flights


class TestFetchLiveFlights:
    def test_limits_flights_in_bounds(self) -> None:
        client = Mock(spec=Client)
        client.live = Mock()
        client.live.flight_positions.get_light.return_value = SimpleNamespace(
            data=["DAL1", "DAL2", "DAL3"],
        )
        bounds = Boundary(north=41.0, south=40.0, west=-74.5, east=-73.0)

        flights = fetch_live_flights(client, bounds=bounds, limit_number=2)

        assert flights == ["DAL1", "DAL2"]
        client.live.flight_positions.get_light.assert_called_once_with(bounds=bounds)
