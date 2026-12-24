import subprocess


class TestSmoke:
    def test_cli_starts(self) -> None:
        result = subprocess.run(
            ["mineru", "--help"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        assert "Usage:" in result.stdout
