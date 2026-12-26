import subprocess
import sys
from pathlib import Path


class TestMain:
    def test_runs_flow(self, tmp_path: Path) -> None:
        flow_path = Path(__file__).with_name("main.py")

        result = subprocess.run(  # noqa: S603
            [sys.executable, str(flow_path), "run", "--name", "Rose"],
            cwd=tmp_path,
            env={"HOME": str(tmp_path), "USERNAME": "test"},
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        assert "Hello, Rose!" in result.stdout
        assert "Processed numbers: [2, 4, 6, 8, 10]" in result.stdout
        assert "Sum: 15, Average: 3.0" in result.stdout
