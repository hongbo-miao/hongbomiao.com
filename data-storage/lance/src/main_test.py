from pathlib import Path

import main
import pytest


class TestMain:
    def test_finds_query_vector_first(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)

        main.main()

        assert "Result 1/5: Distance: 0.0000" in caplog.text
