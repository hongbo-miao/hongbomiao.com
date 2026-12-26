from pathlib import Path

import main
import pytest


class TestMain:
    def test_finds_people_older_than_25(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")

        main.main(tmp_path / "people.duckdb")

        result = caplog.messages[-1]
        assert "Bob" in result
        assert "Alice" not in result
