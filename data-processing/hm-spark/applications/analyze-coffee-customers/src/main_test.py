from pathlib import Path

import main
import pytest


class TestMain:
    def test_shows_nearby_customers(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data").mkdir()
        (tmp_path / "data/testpoint.csv").write_text("0.0,0.0\n1.0,0.0\n9.0,9.0\n")

        main.main()

        output = capsys.readouterr().out
        assert "POINT (1 0)" in output
        assert "POINT (9 9)" not in output
