"""Start, supervise and stop the local chat server (no Streamlit import)."""

import http.client
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType

HOST = "127.0.0.1"
DEFAULT_PORT = 8501
HEALTH_PATH = "/_stcore/health"
READY_TIMEOUT = 120.0
MODEL_DIR_ENV = "INFERENCE_LAB_CHAT_MODEL_DIR"
MODEL_NAME_ENV = "INFERENCE_LAB_CHAT_MODEL_NAME"
PARENT_PID_ENV = "INFERENCE_LAB_PARENT_PID"
PACKAGE_DIR = Path(__file__).parent

# Passed on the command line, which takes precedence over environment
# variables and config.toml files, so user configuration cannot widen
# exposure. An empty allow-list stops inherited cross-origin access.
SERVER_FLAGS = (
    "--server.address",
    HOST,
    "--server.enableCORS",
    "true",
    "--server.corsAllowedOrigins",
    "",
    "--server.enableXsrfProtection",
    "true",
    "--server.enableStaticServing",
    "false",
    "--server.baseUrlPath",
    "",
    "--server.headless",
    "true",
    "--browser.gatherUsageStats",
    "false",
    "--server.fileWatcherType",
    "none",
    "--client.toolbarMode",
    "minimal",
    "--client.showErrorDetails",
    "none",
    "--logger.level",
    "warning",
)


class ServerStartError(Exception):
    """The chat server process could not be created; message is printable."""


def port_available(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def build_command(port: int, app: Path | None = None) -> list[str]:
    """Command for the child: our wrapper, which then runs ``streamlit run``."""
    if app is None:
        app = PACKAGE_DIR / "chat_app.py"
    return [
        sys.executable,
        "-m",
        "inference_lab.chat_server",
        str(app),
        "--server.port",
        str(port),
        *SERVER_FLAGS,
    ]


def build_env(model_dir: Path, model_name: str) -> dict[str, str]:
    """Child environment: no inherited Streamlit settings, plus our own."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("STREAMLIT_")}
    env.update(
        {
            MODEL_DIR_ENV: str(model_dir.resolve()),
            MODEL_NAME_ENV: model_name,
            PARENT_PID_ENV: str(os.getpid()),
            "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        }
    )
    return env


class _Terminated(Exception):
    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def stop_child(proc: subprocess.Popen[bytes], grace: float = 5.0) -> None:
    """Ask the child to stop, escalating to SIGTERM then SIGKILL; always reap."""
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, min(2.0, grace))):
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def health_ok(port: int, host: str = HOST, path: str = HEALTH_PATH) -> bool:
    """True if the local server answers 200 on ``path``.

    A direct connection to the loopback address: unlike ``urllib``, this
    never goes through ``HTTP_PROXY`` or similar settings, and never follows
    redirects.
    """
    connection = http.client.HTTPConnection(host, port, timeout=1)
    try:
        connection.request("GET", path)
        return connection.getresponse().status == 200
    except OSError:
        return False
    finally:
        connection.close()


def run_server(
    cmd: Sequence[str],
    env: dict[str, str],
    grace: float = 5.0,
    *,
    ready_port: int | None = None,
    on_ready: Callable[[], None] | None = None,
    ready_timeout: float = READY_TIMEOUT,
) -> tuple[int, str | None]:
    """Run the child until it exits or this process is interrupted.

    Returns ``(exit_code, reason)`` where ``reason`` is ``"interrupted"`` when
    stopped by Ctrl+C or a termination signal, else ``None``. With
    ``ready_port``, the server must answer its health check within
    ``ready_timeout`` seconds; ``on_ready`` is then called once, otherwise the
    child is stopped and ``ServerStartError`` raised. ``ServerStartError`` is
    also raised if the process cannot be created. Signal handlers are always
    restored and the child is always reaped.
    """

    def on_signal(signum: int, frame: FrameType | None) -> None:
        raise _Terminated(signum)

    previous = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGHUP)}
    proc: subprocess.Popen[bytes] | None = None
    result: tuple[int, str | None]
    try:
        try:
            proc = subprocess.Popen(list(cmd), env=env, cwd=PACKAGE_DIR)
        except OSError as exc:
            raise ServerStartError(
                f"could not start the chat server ({type(exc).__name__}: "
                f"{exc.strerror or exc})"
            ) from exc
        if ready_port is not None:
            deadline = time.monotonic() + ready_timeout
            while proc.poll() is None and not health_ok(ready_port):
                if time.monotonic() >= deadline:
                    raise ServerStartError(
                        f"the chat server did not become ready within "
                        f"{ready_timeout:g} seconds on {HOST}:{ready_port}"
                    )
                time.sleep(0.2)
            if proc.poll() is None and on_ready is not None:
                on_ready()
        result = (proc.wait(), None)
    except KeyboardInterrupt:
        result = (130, "interrupted")
    except _Terminated as exc:
        result = (128 + exc.signum, "interrupted")
    finally:
        if proc is not None:
            stop_child(proc, grace)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return result


def start_parent_watchdog(
    parent_pid: int,
    on_orphan: Callable[[], None],
    interval: float = 1.0,
    getppid: Callable[[], int] = os.getppid,
) -> threading.Thread:
    """End this process if the supervising CLI disappears (e.g. SIGKILL)."""

    def watch() -> None:
        while getppid() == parent_pid:
            time.sleep(interval)
        on_orphan()

    thread = threading.Thread(target=watch, name="parent-watchdog", daemon=True)
    thread.start()
    return thread
