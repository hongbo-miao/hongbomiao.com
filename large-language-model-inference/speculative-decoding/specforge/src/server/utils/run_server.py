import os
import signal
import socket
import subprocess
import time
from collections.abc import Generator
from contextlib import contextmanager

import httpx

STARTUP_TIMEOUT_S = 1800
SHUTDOWN_TIMEOUT_S = 60


@contextmanager
def run_server(command: list[str], server_url: str) -> Generator[None]:
    check_port_is_free(server_url)
    process = subprocess.Popen(command, start_new_session=True)  # noqa: S603
    try:
        wait_until_healthy(process, server_url)
        yield
    finally:
        stop_process_group(process)


def check_port_is_free(server_url: str) -> None:
    url = httpx.URL(server_url)
    with socket.socket() as connection:
        if connection.connect_ex((url.host, url.port)) == 0:
            msg = f"{server_url} is already in use"
            raise RuntimeError(msg)


def wait_until_healthy(process: subprocess.Popen[bytes], server_url: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            msg = f"The server exited with code {process.returncode}"
            raise RuntimeError(msg)
        try:
            response = httpx.get(f"{server_url}/health_generate", timeout=30)
            if response.status_code == httpx.codes.OK:
                return
        except httpx.TransportError:
            pass
        time.sleep(2)
    msg = f"The server was not ready after {STARTUP_TIMEOUT_S} seconds"
    raise TimeoutError(msg)


def stop_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=SHUTDOWN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()
