import json
import runpy
from pathlib import Path

import httpx
import pytest
import upload_dashboard


class TestUploadDashboard:
    def test_uploads_dashboard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        requests: list[httpx.Request] = []

        def handle_request(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200)

        client = httpx.Client(transport=httpx.MockTransport(handle_request))
        monkeypatch.setattr(httpx, "Client", lambda: client)
        dashboard_path = Path(__file__).parent / "hm.dashboard.py"

        upload_dashboard.upload_to_grafana(
            runpy.run_path(str(dashboard_path))["dashboard"],
        )

        assert requests[0].url.path == "/api/dashboards/db"
        assert len(json.loads(requests[0].content)["dashboard"]["panels"]) == 3
