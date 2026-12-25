import subprocess


class TestSmoke:
    def test_cli_starts(self) -> None:
        result = subprocess.run(
            ["rerun", "--version"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        assert "rerun" in result.stdout
