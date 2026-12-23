import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from inference_lab import generation, main
from inference_lab.generation import Runtime


def test_installed_cli_starts() -> None:
    cli = Path(sys.executable).with_name("inference-lab")
    result = subprocess.run(
        [cli], capture_output=True, text=True, timeout=10, check=True
    )
    assert "usage:" in result.stdout


def test_help_does_not_import_mlx(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["run", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--max-tokens" in out and "default: 256" in out and "--download" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "hi"],
        ["run", "   ", "--model", "m"],
        ["run", "hi", "--model", "m", "--max-tokens", "0"],
        ["run", "hi", "--model", "m", "--max-tokens", "abc"],
        ["run", "--model", "m"],
    ],
)
def test_invalid_arguments_exit_2(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom() -> None:
        raise AssertionError("model access attempted")

    monkeypatch.setattr(generation, "check_platform", boom)
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "usage:" in captured.err


class FakeTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
        assert kw == {"add_generation_prompt": True, "tokenize": False}
        return f"<user>{messages[0]['content']}"

    bos_token = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]


class FakeRuntime:
    def __init__(self, cached: set[str] | None = None) -> None:
        self.cached = cached or set()
        self.calls: list[tuple[Any, ...]] = []

    def runtime(self) -> Runtime:
        def snapshot(repo: str, download: bool) -> str:
            self.calls.append(("snapshot", repo, download))
            if repo in self.cached or download:
                return str(self.model_dir)
            raise FileNotFoundError(repo)

        def load(path: str) -> tuple[Any, Any]:
            self.calls.append(("load", path))
            return "model", FakeTokenizer()

        def stream(
            model: Any, tok: Any, prompt: list[int], max_tokens: int, temperature: float
        ) -> Iterator[str]:
            self.calls.append(("generate", "".join(map(chr, prompt)), max_tokens))
            yield from ("the ", "answer")

        return Runtime(snapshot=snapshot, load=load, stream=stream)

    model_dir: Path = Path()


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    return path


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, model_dir: Path) -> FakeRuntime:
    fake = FakeRuntime({"org/cached"})
    fake.model_dir = model_dir
    monkeypatch.setattr(generation, "check_platform", lambda: None)
    monkeypatch.setattr(generation, "load_runtime", fake.runtime)
    return fake


def test_generates_from_directory(
    fake: FakeRuntime, model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["run", "hello", "--model", str(model_dir), "--max-tokens", "64"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "the answer\n" and captured.err == ""
    assert ("generate", "<user>hello", 64) in fake.calls
    assert not any(c[0] == "snapshot" for c in fake.calls)


def test_default_max_tokens_is_256(fake: FakeRuntime, model_dir: Path) -> None:
    assert main(["run", "hi", "--model", str(model_dir)]) == 0
    assert ("generate", "<user>hi", 256) in fake.calls


def test_cached_repo_id_never_downloads(fake: FakeRuntime) -> None:
    assert main(["run", "hi", "--model", "org/cached"]) == 0
    assert ("snapshot", "org/cached", False) in fake.calls


def test_cold_cache_without_download(
    fake: FakeRuntime, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "secret", "--model", "org/cold"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "--download" in captured.err
    assert "Traceback" not in captured.err and "secret" not in captured.err
    assert ("snapshot", "org/cold", False) in fake.calls


def test_download_flag_allows_fetch(fake: FakeRuntime) -> None:
    assert main(["run", "hi", "--model", "org/cold", "--download"]) == 0
    assert ("snapshot", "org/cold", True) in fake.calls


def test_missing_directory(
    fake: FakeRuntime, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "hi", "--model", "./nope/model"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "not found" in captured.err
    assert not any(c[0] == "snapshot" for c in fake.calls)


def test_rejects_remote_code(
    fake: FakeRuntime, model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (model_dir / "config.json").write_text(json.dumps({"auto_map": {"x": "y"}}))
    assert main(["run", "hi", "--model", str(model_dir)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "custom repository code" in captured.err
    assert not any(c[0] in ("load", "generate") for c in fake.calls)


def test_incompatible_directory(
    fake: FakeRuntime, model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (model_dir / "config.json").unlink()
    assert main(["run", "hi", "--model", str(model_dir)]) == 1
    assert capsys.readouterr().out == ""


def test_load_and_generation_failures_are_clean(
    monkeypatch: pytest.MonkeyPatch,
    model_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(generation, "check_platform", lambda: None)

    def failing_load(path: str) -> tuple[Any, Any]:
        raise ValueError("bad weights")

    def failing_generate(
        m: Any, t: Any, prompt: list[int], n: int, temp: float
    ) -> Iterator[str]:
        raise RuntimeError(f"oops {prompt}")
        yield ""

    for runtime in (
        Runtime(lambda r, d: "", failing_load, failing_generate),
        Runtime(lambda r, d: "", lambda p: ("m", FakeTokenizer()), failing_generate),
    ):
        monkeypatch.setattr(generation, "load_runtime", lambda rt=runtime: rt)
        assert main(["run", "private prompt", "--model", str(model_dir)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Traceback" not in captured.err
        assert "private prompt" not in captured.err
        assert captured.err.startswith("inference-lab: error:")


def test_unsupported_platform(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(generation.sys, "platform", "linux")
    assert main(["run", "hi", "--model", "org/m", "--download"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "Apple Silicon" in captured.err


def test_missing_runtime(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(generation, "check_platform", lambda: None)
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    assert main(["run", "hi", "--model", "org/m", "--download"]) == 1
    assert "uv sync --extra mlx" in capsys.readouterr().err
