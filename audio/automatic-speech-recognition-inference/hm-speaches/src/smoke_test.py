import subprocess


class TestSmoke:
    def test_cli_starts(self) -> None:
        result = subprocess.run(
            ["speaches-cli", "--help"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )

        assert "registry" in result.stdout
