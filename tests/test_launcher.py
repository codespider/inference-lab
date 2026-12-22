import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from inference_lab import chat_launcher, chat_server

STUB = textwrap.dedent(
    """
    import os, signal, sys, time
    pidfile, mode = sys.argv[1], sys.argv[2]
    if mode == "stubborn":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open(pidfile, "w").write(str(os.getpid()))
    time.sleep(60)
    """
)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for(path: Path, timeout: float = 10.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text():
            return int(path.read_text())
        time.sleep(0.02)
    raise AssertionError("child did not start")


def start_stub(tmp_path: Path, mode: str) -> tuple[list[str], Path]:
    script = tmp_path / "stub.py"
    script.write_text(STUB)
    pidfile = tmp_path / "pid"
    return [sys.executable, str(script), str(pidfile), mode], pidfile


@pytest.fixture(autouse=True)
def interruptible() -> Iterator[None]:
    # Background shells start processes with SIGINT ignored; tests need Ctrl+C.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def signal_later(sig: int, pidfile: Path) -> threading.Thread:
    def go() -> None:
        wait_for(pidfile)
        time.sleep(0.1)
        os.kill(os.getpid(), sig)

    thread = threading.Thread(target=go)
    thread.start()
    return thread


@pytest.mark.parametrize(
    ("sig", "code"),
    [(signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)],
)
def test_stop_paths_end_child(tmp_path: Path, sig: int, code: int) -> None:
    cmd, pidfile = start_stub(tmp_path, "normal")
    thread = signal_later(sig, pidfile)
    result = chat_launcher.run_server(cmd, dict(os.environ), grace=5.0)
    thread.join()
    assert result == (code, "interrupted")
    assert not alive(int(pidfile.read_text()))


def test_unresponsive_child_is_killed(tmp_path: Path) -> None:
    cmd, pidfile = start_stub(tmp_path, "stubborn")
    thread = signal_later(signal.SIGINT, pidfile)
    start = time.monotonic()
    code, reason = chat_launcher.run_server(cmd, dict(os.environ), grace=0.3)
    thread.join()
    assert reason == "interrupted" and code == 130
    assert time.monotonic() - start < 5
    assert not alive(int(pidfile.read_text()))


def test_signal_handlers_are_restored(tmp_path: Path) -> None:
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP))
    chat_launcher.run_server([sys.executable, "-c", "pass"], dict(os.environ))
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)) == before


def test_early_exit_status_is_returned() -> None:
    result = chat_launcher.run_server(
        [sys.executable, "-c", "raise SystemExit(3)"], dict(os.environ)
    )
    assert result == (3, None)


def test_watchdog_fires_when_parent_changes() -> None:
    ppids = iter([100, 100, 1])
    fired = threading.Event()
    chat_launcher.start_parent_watchdog(
        100, fired.set, interval=0.01, getppid=lambda: next(ppids)
    )
    assert fired.wait(5)


def test_orphaned_child_exits_when_parent_is_killed(tmp_path: Path) -> None:
    child = tmp_path / "child.py"
    child.write_text(
        textwrap.dedent(
            """
            import os, sys, time
            from inference_lab.chat_launcher import start_parent_watchdog
            open(sys.argv[2], "w").write(str(os.getpid()))
            start_parent_watchdog(int(sys.argv[1]), lambda: os._exit(0), interval=0.1)
            time.sleep(60)
            """
        )
    )
    parent = tmp_path / "parent.py"
    parent.write_text(
        textwrap.dedent(
            """
            import os, subprocess, sys, time
            subprocess.Popen([sys.executable, sys.argv[1], str(os.getpid()), sys.argv[2]])
            time.sleep(60)
            """
        )
    )
    pidfile = tmp_path / "child.pid"
    proc = subprocess.Popen([sys.executable, str(parent), str(child), str(pidfile)])
    child_pid = wait_for(pidfile)
    try:
        proc.kill()  # SIGKILL: no chance to clean up
        proc.wait()
        deadline = time.monotonic() + 10
        while alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not alive(child_pid)
    finally:
        if alive(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_server_entry_ends_process_with_term(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[int, int]] = []
    timers: list[tuple[float, object]] = []

    class FakeTimer:
        def __init__(self, delay: float, fn: object, args: tuple[object, ...]) -> None:
            timers.append((delay, fn))

        def start(self) -> None:
            pass

    monkeypatch.setattr(
        chat_server.os, "kill", lambda pid, sig: sent.append((pid, sig))
    )
    monkeypatch.setattr(chat_server.threading, "Timer", FakeTimer)
    chat_server._end_process()
    assert sent == [(os.getpid(), signal.SIGTERM)]
    assert timers and timers[0][1] is os._exit  # force-exit fallback


def test_command_uses_loopback_and_wrapper() -> None:
    cmd = chat_launcher.build_command(8600)
    assert cmd[1:3] == ["-m", "inference_lab.chat_server"]
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false"


def test_start_failure_restores_handlers_and_raises_clean_error() -> None:
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP))
    with pytest.raises(chat_launcher.ServerStartError, match="could not start"):
        chat_launcher.run_server(["/nonexistent/inference-lab-child"], dict(os.environ))
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGHUP)) == before


def test_interrupt_during_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    before = signal.getsignal(signal.SIGTERM)

    def interrupted(*a: object, **k: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(chat_launcher.subprocess, "Popen", interrupted)
    assert chat_launcher.run_server(["x"], {}) == (130, "interrupted")
    assert signal.getsignal(signal.SIGTERM) == before


HEALTH_STUB = textwrap.dedent(
    """
    import http.server, os, sys, time
    port, status, pidfile = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    open(pidfile, "w").write(str(os.getpid()))
    time.sleep(0.3)  # not ready immediately
    served = []
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if status == 302 and self.path == "/ok":
                self.send_response(200); self.end_headers()  # redirect target
            elif status == 302:
                self.send_response(302); self.send_header("Location", "/ok")
                self.end_headers()
            else:
                self.send_response(status); self.end_headers()
            served.append(self.path)
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", port), H)
    srv.timeout = 0.1
    while status != 200 or not served:  # unhealthy stubs serve until killed
        srv.handle_request()
    time.sleep(0.2)
    """
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def health_stub(tmp_path: Path, port: int, status: int) -> tuple[list[str], Path]:
    script = tmp_path / "health_stub.py"
    script.write_text(HEALTH_STUB)
    pidfile = tmp_path / "health.pid"
    return [sys.executable, str(script), str(port), str(status), str(pidfile)], pidfile


def test_ready_callback_fires_once_health_answers(tmp_path: Path) -> None:
    port = free_port()
    cmd, _ = health_stub(tmp_path, port, 200)
    ready: list[str] = []
    code, reason = chat_launcher.run_server(
        cmd, dict(os.environ), ready_port=port, on_ready=lambda: ready.append("x")
    )
    assert ready == ["x"] and (code, reason) == (0, None)


def test_readiness_ignores_http_proxies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RE-003: the health check must never be sent to a proxy."""
    proxy = socket.socket()
    proxy.bind(("127.0.0.1", 0))
    proxy.listen()
    proxy.settimeout(0.5)
    proxy_url = f"http://127.0.0.1:{proxy.getsockname()[1]}"
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, proxy_url)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    port = free_port()
    cmd, _ = health_stub(tmp_path, port, 200)
    ready: list[str] = []
    try:
        result = chat_launcher.run_server(
            cmd, dict(os.environ), ready_port=port, on_ready=lambda: ready.append("x")
        )
        assert ready == ["x"] and result == (0, None)
        with pytest.raises(TimeoutError):
            proxy.accept()  # nobody connected to the proxy
    finally:
        proxy.close()


def test_readiness_timeout_stops_child_with_error(tmp_path: Path) -> None:
    """RE-006: a live but never-healthy server is an error, not a silent hang."""
    port = free_port()
    cmd, pidfile = health_stub(tmp_path, port, 503)
    ready: list[str] = []
    before = signal.getsignal(signal.SIGTERM)
    start = time.monotonic()
    with pytest.raises(chat_launcher.ServerStartError, match="did not become ready"):
        chat_launcher.run_server(
            cmd,
            dict(os.environ),
            ready_port=port,
            on_ready=lambda: ready.append("x"),
            ready_timeout=1.0,
        )
    assert time.monotonic() - start < 10
    assert ready == [] and not alive(wait_for(pidfile))
    assert signal.getsignal(signal.SIGTERM) == before


def test_ready_callback_not_called_when_child_dies() -> None:
    ready: list[str] = []
    result = chat_launcher.run_server(
        [sys.executable, "-c", "raise SystemExit(2)"],
        dict(os.environ),
        ready_port=free_port(),
        on_ready=lambda: ready.append("x"),
    )
    assert result == (2, None) and ready == []


def test_health_check_does_not_follow_redirects(tmp_path: Path) -> None:
    port = free_port()
    cmd, _ = health_stub(tmp_path, port, 302)
    proc = subprocess.Popen(cmd)
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                with socket_connect(port):
                    break
            except OSError:
                time.sleep(0.05)
        assert chat_launcher.health_ok(port) is False
    finally:
        chat_launcher.stop_child(proc, grace=1.0)  # type: ignore[arg-type]


def socket_connect(port: int) -> socket.socket:
    return socket.create_connection(("127.0.0.1", port), timeout=0.2)
