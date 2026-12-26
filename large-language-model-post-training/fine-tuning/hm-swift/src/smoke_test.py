import subprocess


class TestSmoke:
    def test_fine_tuning_cli_starts(self) -> None:
        result = subprocess.run(
            ["swift", "sft", "--help"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        assert "usage:" in result.stdout
