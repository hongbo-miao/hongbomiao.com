import main
import pytest


class TestMain:
    def test_logs_error_rates(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level("INFO")

        main.main()

        assert "Word Error Rate (WER): 50.00%" in caplog.text
