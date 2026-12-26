import subprocess


class TestSmoke:
    def test_cli_starts(self) -> None:
        result = subprocess.run(
            ["llamafactory-cli", "version"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        assert "LLaMA Factory" in result.stdout
