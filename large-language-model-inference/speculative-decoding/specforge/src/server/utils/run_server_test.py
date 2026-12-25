import http.server
import sys
import threading

import pytest
from server.utils.run_server import run_server


class HealthyHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()


class TestRunServer:
    def test_rejects_server_already_on_port(self) -> None:
        with http.server.HTTPServer(("127.0.0.1", 0), HealthyHandler) as other_server:
            threading.Thread(target=other_server.serve_forever, daemon=True).start()
            server_url = f"http://127.0.0.1:{other_server.server_port}"
            command = [sys.executable, "-c", "import time; time.sleep(60)"]
            try:
                with (
                    pytest.raises(RuntimeError, match="already in use"),
                    run_server(command, server_url),
                ):
                    pass
            finally:
                other_server.shutdown()
