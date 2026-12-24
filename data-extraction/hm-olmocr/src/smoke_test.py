import subprocess
import sys


class TestSmoke:
    def test_pipeline_cli_starts(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "olmocr.pipeline", "--help"],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        assert "--pdfs" in result.stdout
