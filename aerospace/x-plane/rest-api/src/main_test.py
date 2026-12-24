import json

import httpx
from main import send_command


class TestSendCommand:
    def test_looks_up_dataref_and_sets_value(self) -> None:
        requests: list[httpx.Request] = []

        def handle_request(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"data": [{"id": 42}]})

        with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
            send_command(client, "sim/flap_ratio", 0.25, {})

        assert [request.method for request in requests] == ["GET", "PATCH"]
        assert requests[0].url.params["filter[name]"] == "sim/flap_ratio"
        assert requests[1].url.path == "/api/v2/datarefs/42/value"
        assert json.loads(requests[1].content) == {"data": 0.25}
