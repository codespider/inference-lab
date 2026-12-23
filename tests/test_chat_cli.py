import itertools
from pathlib import Path
from typing import Any

import pytest

from inference_lab import chat_launcher, generation, main
from inference_lab.generation import GenerationError, Runtime


def fake_runtime(model_dir: Path | None = None, cached: bool = True) -> Runtime:
    def snapshot(repo: str, download: bool) -> str:
        if model_dir is not None and (cached or download):
            return str(model_dir)
        raise FileNotFoundError(repo)

    return Runtime(snapshot, lambda p: ("m", None), lambda *a: iter(()))


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text("{}")
    return path


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []

    def fake_run(cmd: Any, env: dict[str, str], **kw: Any) -> tuple[int, None]:
        calls.append((list(cmd), env, kw))
        return 0, None

    monkeypatch.setattr(chat_launcher, "run_server", fake_run)
    monkeypatch.setattr(generation, "check_platform", lambda: None)
    monkeypatch.setattr(generation, "check_chat_dependencies", lambda: None)
    return calls


@pytest.mark.parametrize(
    "argv",
    [
        ["chat"],
        ["chat", "--model", "m", "--port", "0"],
        ["chat", "--model", "m", "--port", "70000"],
        ["chat", "--model", "m", "--port", "x"],
    ],
)
def test_usage_errors_exit_2_before_other_checks(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom() -> None:
        raise AssertionError("checked before arguments")

    monkeypatch.setattr(generation, "check_platform", boom)
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "usage:" in capsys.readouterr().err


def test_chat_help_and_usage_do_not_import_heavy_modules() -> None:
    import subprocess
    import sys

    code = (
        "import sys; from inference_lab import main\n"
        "for argv in ([], ['chat', '--help'], ['--help']):\n"
        "    try: main(argv)\n"
        "    except SystemExit: pass\n"
        "bad = [m for m in ('streamlit', 'mlx', 'mlx_lm', 'huggingface_hub') if m in sys.modules]\n"
        "print(bad)"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().endswith("[]")
    assert "chat" in result.stdout


def test_launch_passes_loopback_flags_and_model(
    launched: list[Any], monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime())
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    assert main(["chat", "--model", str(model_dir), "--port", "8600"]) == 0
    cmd, env, kw = launched[0]
    flags = dict(itertools.pairwise(cmd))
    assert "--server.port" in cmd and cmd[cmd.index("--server.port") + 1] == "8600"
    assert flags["--server.address"] == "127.0.0.1"
    assert flags["--browser.gatherUsageStats"] == "false"
    # Security protections are enforced, not inherited from user config.
    assert flags["--server.enableCORS"] == "true"
    assert flags["--server.enableXsrfProtection"] == "true"
    assert flags["--server.corsAllowedOrigins"] == ""
    assert env[chat_launcher.MODEL_DIR_ENV] == str(model_dir.resolve())
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    assert kw["ready_port"] == 8600


def test_default_port(
    launched: list[Any], monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime())
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    main(["chat", "--model", str(model_dir)])
    cmd = launched[0][0]
    assert cmd[cmd.index("--server.port") + 1] == "8501"


def test_occupied_port_fails_before_resolution_and_download(
    launched: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    resolved: list[str] = []

    def snapshot(repo: str, download: bool) -> str:
        resolved.append(repo)
        return ""

    runtime = Runtime(
        snapshot,
        lambda p: ("m", None),
        lambda *a: iter(()),
    )
    monkeypatch.setattr(generation, "load_runtime", lambda: runtime)
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: False)
    assert main(["chat", "--model", "org/m", "--download", "--port", "8600"]) == 1
    err = capsys.readouterr().err
    assert "8600" in err and "--port" in err
    assert resolved == [] and launched == []


def test_real_occupied_port_detected() -> None:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        assert not chat_launcher.port_available(port)
    assert chat_launcher.port_available(port)


@pytest.mark.parametrize("failure", ["platform", "ui", "mlx"])
def test_missing_requirements_exit_1_without_server(
    failure: str,
    launched: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail() -> None:
        raise GenerationError(f"{failure} problem")

    if failure == "platform":
        monkeypatch.setattr(generation, "check_platform", fail)
    elif failure == "ui":
        monkeypatch.setattr(generation, "check_chat_dependencies", fail)
    else:
        monkeypatch.setattr(generation, "load_runtime", fail)
    assert main(["chat", "--model", "org/m", "--download"]) == 1
    assert f"{failure} problem" in capsys.readouterr().err
    assert launched == []


def test_cold_cache_and_remote_code_start_no_server(
    launched: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    model_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime(None))
    assert main(["chat", "--model", "org/cold"]) == 1
    assert "--download" in capsys.readouterr().err
    (model_dir / "config.json").write_text('{"auto_map": {"a": "b"}}')
    assert main(["chat", "--model", str(model_dir)]) == 1
    assert "custom repository code" in capsys.readouterr().err
    assert launched == []


def test_server_crash_reports_exit_1(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(generation, "check_platform", lambda: None)
    monkeypatch.setattr(generation, "check_chat_dependencies", lambda: None)
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime())
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    monkeypatch.setattr(chat_launcher, "run_server", lambda *a, **k: (3, None))
    assert main(["chat", "--model", str(model_dir)]) == 1
    assert "status 3" in capsys.readouterr().err


def test_ctrl_c_exit_code_passes_through(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    monkeypatch.setattr(generation, "check_platform", lambda: None)
    monkeypatch.setattr(generation, "check_chat_dependencies", lambda: None)
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime())
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    monkeypatch.setattr(
        chat_launcher, "run_server", lambda *a, **k: (130, "interrupted")
    )
    assert main(["chat", "--model", str(model_dir)]) == 130


def test_inherited_streamlit_environment_is_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("STREAMLIT_SERVER_ENABLE_CORS", "false")
    monkeypatch.setenv("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")
    env = chat_launcher.build_env(tmp_path, "m")
    assert "STREAMLIT_SERVER_ENABLE_CORS" not in env
    assert "STREAMLIT_SERVER_ADDRESS" not in env
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"


def test_url_printed_only_when_server_is_ready(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(generation, "check_platform", lambda: None)
    monkeypatch.setattr(generation, "check_chat_dependencies", lambda: None)
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime())
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    seen: list[str] = []

    def fake_run(cmd: Any, env: Any, **kw: Any) -> tuple[int, None]:
        seen.append(capsys.readouterr().err)  # nothing printed before readiness
        kw["on_ready"]()
        return 0, None

    monkeypatch.setattr(chat_launcher, "run_server", fake_run)
    assert main(["chat", "--model", str(model_dir)]) == 0
    assert seen == [""]
    assert "http://127.0.0.1:8501" in capsys.readouterr().err


def test_server_start_failure_is_a_clean_error(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(generation, "check_platform", lambda: None)
    monkeypatch.setattr(generation, "check_chat_dependencies", lambda: None)
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime())
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)

    def no_exec(*a: Any, **k: Any) -> Any:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(chat_launcher.subprocess, "Popen", no_exec)
    assert main(["chat", "--model", str(model_dir)]) == 1
    err = capsys.readouterr().err
    assert "could not start the chat server" in err and "Traceback" not in err


def test_resolution_runtime_is_closed(
    launched: list[Any], monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    closed: list[str] = []
    runtime = fake_runtime()
    runtime = Runtime(
        runtime.snapshot, runtime.load, runtime.stream, close=lambda: closed.append("x")
    )
    monkeypatch.setattr(generation, "load_runtime", lambda: runtime)
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    assert main(["chat", "--model", str(model_dir)]) == 0
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: False)
    assert main(["chat", "--model", str(model_dir)]) == 1
    assert closed == ["x", "x"]


@pytest.mark.parametrize("key", ["auto_map", "model_file"])
def test_custom_code_models_start_no_server(
    key: str,
    launched: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    model_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    monkeypatch.setattr(generation, "load_runtime", lambda: fake_runtime())
    (model_dir / "config.json").write_text(f'{{"{key}": "x"}}')
    assert main(["chat", "--model", str(model_dir)]) == 1
    assert "not supported" in capsys.readouterr().err
    assert launched == []


@pytest.mark.parametrize("command", ["run", "chat"])
def test_invalid_home_directory_in_model_path(
    command: str,
    launched: list[Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    downloads: list[str] = []

    def snapshot(repo: str, download: bool) -> str:
        downloads.append(repo)
        return ""

    runtime = Runtime(snapshot, lambda p: ("m", None), lambda *a: iter(()))
    monkeypatch.setattr(generation, "load_runtime", lambda: runtime)
    monkeypatch.setattr(chat_launcher, "port_available", lambda p: True)
    argv = [command] + (["hi"] if command == "run" else [])
    assert main([*argv, "--model", "~no_such_user_239849/m", "--download"]) == 1
    err = capsys.readouterr().err
    assert "home directory" in err and "Traceback" not in err
    assert downloads == [] and launched == []
