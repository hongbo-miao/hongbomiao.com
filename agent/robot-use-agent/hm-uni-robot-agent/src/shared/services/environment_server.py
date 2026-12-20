import logging
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import httpx
from robouse.tasks import bundled_tasks_root

logger = logging.getLogger(__name__)


def get_task_dir(task: str) -> Path:
    """Resolve a bundled RoboUse task such as 'libero-style/libero-cube-on-plate'."""
    task_dir = Path(bundled_tasks_root()) / task
    if not (task_dir / "task.md").is_file():
        message = f"Unknown RoboUse task: {task}"
        raise ValueError(message)
    return task_dir


@contextmanager
def run_environment_server(
    task_dir: Path,
    output_dir: Path,
    run_id: str,
    port: int,
    cameras: list[str],
    startup_timeout_s: float = 60.0,
) -> Generator[str]:
    """Launch the RoboUse MuJoCo tabletop service for one episode and yield its URL."""
    url = f"http://127.0.0.1:{port}"
    # The server refuses an existing output directory, so keep the log beside it.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_dir.parent / "environment_server.log"
    command = [
        sys.executable,
        "-m",
        "uni_robot_agent.integrations.robouse.environment.server",
        "--task-dir",
        str(task_dir),
        "--backend",
        "tabletop",
        "--cameras",
        *cameras,
        "--no-depth",
        "--output-dir",
        str(output_dir),
        "--run-id",
        run_id,
        "--port",
        str(port),
    ]
    with log_path.open("w") as log_file:
        process = subprocess.Popen(  # noqa: S603
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + startup_timeout_s
            while True:
                if process.poll() is not None:
                    message = f"Environment server exited early; see {log_path}"
                    raise RuntimeError(message)
                try:
                    if httpx.get(f"{url}/info", timeout=1.0).is_success:
                        break
                except httpx.TransportError:
                    pass
                if time.monotonic() > deadline:
                    message = f"Environment server did not start; see {log_path}"
                    raise TimeoutError(message)
                time.sleep(0.5)
            logger.info(f"Environment server ready at {url}")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
