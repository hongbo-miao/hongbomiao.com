from pathlib import Path

import main
import pytest


class TestMain:
    def test_inserts_and_updates_users(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)

        main.main()

        assert "name=Alice Smith" in caplog.text
        assert "Total users: 2" in caplog.text
