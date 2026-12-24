import main
import pytest


class TestMain:
    def test_unpacks_packed_values(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level("INFO")

        main.main()

        assert "size = 12" in caplog.text
        assert "unpacked_data = (1, 1000, 2000, b'A')" in caplog.text
