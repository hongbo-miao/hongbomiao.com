import main
import pytest


class TestMain:
    def test_shows_only_retired_people(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        main.main()

        output = capsys.readouterr().out
        assert "Charlie" in output
        for name in ("Alice", "Bob", "Dave", "Eve"):
            assert name not in output
