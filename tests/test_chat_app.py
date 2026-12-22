"""Chat page tests; need the optional ``ui`` extra."""

import logging
import os
import socket
import subprocess
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# CI sets INFERENCE_LAB_REQUIRE_UI=1 so a missing Streamlit fails instead of skipping.
if os.environ.get("INFERENCE_LAB_REQUIRE_UI") != "1":
    pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

from inference_lab import chat_launcher, generation
from inference_lab.generation import GenerationError, LoadedModel, Runtime, ThreadWorker

pytestmark = pytest.mark.ui

APP = str(Path(generation.__file__).with_name("chat_app.py"))
SENTINEL = "SENTINEL-PRIVATE-TEXT"


class Tok:
    chat_template = "t"

    def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
        return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    bos_token = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]


class Harness:
    def __init__(self) -> None:
        self.loads = 0
        self.streams: list[tuple[str, int, float]] = []
        self.loaded: list[LoadedModel] = []
        self.reply = "echo"
        self.fail: BaseException | None = None
        self.fail_after_first = False
        self.fail_load = False
        self.released = 0
        self.closed = 0

    def runtime(self) -> Runtime:
        def load(path: str) -> tuple[Any, Any]:
            self.loads += 1
            if self.fail_load:
                raise ValueError("incompatible weights")
            return "model", Tok()

        def stream(
            m: Any, t: Any, tokens: list[int], n: int, temp: float
        ) -> Iterator[str]:
            self.streams.append(("".join(map(chr, tokens)), n, temp))
            if self.fail is not None and not self.fail_after_first:
                raise self.fail
            for i, word in enumerate(self.reply.split(" ")):
                if i == 1 and self.fail is not None:
                    raise self.fail
                yield word + " "

        def release(refs: list[Any]) -> None:
            self.released += 1
            refs.clear()

        def close() -> None:
            self.closed += 1

        return Runtime(lambda r, d: "", load, stream, release, close)


@pytest.fixture
def h(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Harness]:
    import streamlit as st

    st.cache_resource.clear()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    harness = Harness()
    monkeypatch.setenv(chat_launcher.MODEL_DIR_ENV, str(model))
    monkeypatch.setenv(chat_launcher.MODEL_NAME_ENV, "org/model-name")
    monkeypatch.setattr(generation, "load_runtime", harness.runtime)
    real = generation.load_model

    def capture(*a: Any, **k: Any) -> LoadedModel:
        loaded = real(*a, **k)
        harness.loaded.append(loaded)
        return loaded

    monkeypatch.setattr(generation, "load_model", capture)
    yield harness
    st.cache_resource.clear()


def session() -> AppTest:
    return AppTest.from_file(APP, default_timeout=10).run()


def say(at: AppTest, text: str) -> AppTest:
    return at.chat_input[0].set_value(text).run()


def texts(at: AppTest) -> list[str]:
    return ["\n".join(md.value for md in m.markdown) for m in at.chat_message]


def history(at: AppTest) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in at.session_state["messages"]]


def test_title_sidebar_and_defaults(h: Harness) -> None:
    at = session()
    assert not at.exception
    assert at.title[0].value == "Inference Lab"
    assert at.sidebar.text[0].value == "org/model-name"
    assert at.sidebar.slider[0].value == 0.7
    assert at.sidebar.number_input[0].value == 256
    assert [b.label for b in at.sidebar.button] == ["New chat"]  # no Clear control


def test_multi_turn_history_reaches_model_and_model_loads_once(h: Harness) -> None:
    h.reply = "first reply"
    at = session()
    say(at, "q1")
    h.reply = "second"
    say(at, "q2")
    assert texts(at) == ["q1", "first reply", "q2", "second"]
    assert h.streams[-1][0] == "user:q1|assistant:first reply |user:q2"
    assert h.loads == 1


def test_settings_apply_from_next_message_and_survive_new_chat(h: Harness) -> None:
    at = session()
    at.sidebar.slider[0].set_value(1.25)
    at.sidebar.number_input[0].set_value(33)
    say(at, "hi")
    assert h.streams[-1][1:] == (33, 1.25)
    at.sidebar.button[0].click().run()
    assert texts(at) == []
    assert at.sidebar.slider[0].value == 1.25
    assert at.sidebar.number_input[0].value == 33
    say(at, "again")
    assert h.streams[-1][0] == "user:again"  # history was cleared
    assert h.streams[-1][1:] == (33, 1.25)


def test_sessions_are_isolated_but_share_one_model(h: Harness) -> None:
    a, b = session(), session()
    say(a, "alpha-secret")
    a.sidebar.slider[0].set_value(1.9)
    a.run()
    say(b, "beta")
    assert "alpha-secret" not in " ".join(texts(b))
    assert "beta" not in " ".join(texts(a))
    assert b.sidebar.slider[0].value == 0.7
    assert all("alpha-secret" not in s[0] for s in h.streams[1:])
    assert h.loads == 1 and len(h.loaded) == 1
    say(b, "beta2")  # b's later prompt must not include a's turns
    assert "alpha-secret" not in h.streams[-1][0]


def test_generation_error_keeps_history_and_leaks_nothing(h: Harness) -> None:
    at = session()
    say(at, "kept")
    h.fail = RuntimeError(f"boom {SENTINEL}")
    say(at, SENTINEL)
    assert not at.exception
    assert len(at.error) == 1
    shown = at.error[0].value
    assert SENTINEL not in shown and "Traceback" not in shown
    assert "generation failed" in shown
    assert history(at) == [("user", "kept"), ("assistant", "echo ")]
    assert not h.loaded[0].is_generating()
    h.fail = None
    say(at, "next")
    assert h.streams[-1][0] == "user:kept|assistant:echo |user:next"


def test_waiting_message_while_another_session_generates(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.delta_generator import DeltaGenerator

    seen: list[str] = []
    original = DeltaGenerator.caption
    at = session()
    loaded = h.loaded[0]
    assert loaded.lock.acquire(timeout=1)  # another session is generating

    def spy(self: Any, body: Any, *a: Any, **k: Any) -> Any:
        seen.append(str(body))
        if loaded.lock.locked() and len(seen) == 1:
            loaded.lock.release()  # the other session finishes once we wait
        return original(self, body, *a, **k)

    monkeypatch.setattr(DeltaGenerator, "caption", spy)
    say(at, "hello")
    assert seen[0] == "Waiting for model..."
    assert "Waiting" not in " ".join(m.value for m in [*at.markdown, *at.caption])
    assert texts(at) == ["hello", "echo"]
    assert not loaded.is_generating()


def test_external_images_are_never_rendered(h: Harness) -> None:
    h.reply = "see ![x](http://evil.test/r.png) done"
    at = session()
    say(at, "look ![u](http://evil.test/u.png)")
    shown = texts(at)
    assert all("![" not in s for s in shown)
    assert "Image not loaded" in shown[0] and "Image not loaded" in shown[1]


def test_markdown_and_code_render_normally(h: Harness) -> None:
    h.reply = "# T\n\n```py\nx = ![a](http://x/y)\n```\n\nafter **bold**"
    at = session()
    say(at, "q")
    reply = at.chat_message[1]
    assert reply.code[0].value == "x = ![a](http://x/y)"  # code shown unchanged
    assert reply.code[0].language == "py"
    assert [m.value for m in reply.markdown] == ["# T", "after **bold**"]


def test_messages_are_not_logged(
    h: Harness, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    h.reply = f"reply {SENTINEL}"
    with caplog.at_level(logging.DEBUG):
        at = session()
        say(at, f"prompt {SENTINEL}")
        h.fail = RuntimeError(f"boom {SENTINEL}")
        say(at, f"again {SENTINEL}")
    captured = capsys.readouterr()
    logged = caplog.text + captured.out + captured.err
    assert SENTINEL not in logged


def test_cache_release_closes_model_and_runtime(h: Harness) -> None:
    import streamlit as st

    session()
    st.cache_resource.clear()  # Streamlit calls on_release for evicted entries
    assert h.released == 1 and h.closed == 1
    assert h.loaded[0].closed


def test_failed_load_closes_its_runtime_every_time(h: Harness) -> None:
    h.fail_load = True
    for _ in range(3):
        at = session()
        assert "failed to load model" in at.error[0].value and not at.exception
    assert h.loads == 3 and h.closed == 3


def test_failed_load_leaves_no_worker_threads(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def count() -> int:
        return sum(t.name == "ui-leak-probe" for t in threading.enumerate())

    def runtime() -> Runtime:
        worker = ThreadWorker("ui-leak-probe")

        def load(path: str) -> tuple[Any, Any]:
            return worker.call(lambda: int("incompatible"))  # type: ignore[no-any-return]

        return Runtime(
            lambda r, d: "", load, lambda *a: iter(()), close=worker.shutdown
        )

    monkeypatch.setattr(generation, "load_runtime", runtime)
    baseline = count()
    for _ in range(3):
        assert session().error
    assert count() == baseline


@pytest.mark.parametrize("kind", ["stop", "rerun"])
def test_interrupted_reply_commits_nothing(h: Harness, kind: str) -> None:
    from streamlit.runtime.scriptrunner_utils.exceptions import (
        RerunException,
        StopException,
    )
    from streamlit.runtime.scriptrunner_utils.script_requests import RerunData

    at = session()
    h.reply = "first done"
    say(at, "one")
    before = history(at)
    h.reply = "partial reply here"
    h.fail_after_first = True
    h.fail = StopException() if kind == "stop" else RerunException(RerunData())
    say(at, "two")
    assert history(at) == before  # neither half of the turn was committed
    assert not h.loaded[0].is_generating()
    h.fail, h.fail_after_first, h.reply = None, False, "ok"
    say(at, "three")
    # The next prompt alternates roles: no dangling "two".
    assert h.streams[-1][0] == "user:one|assistant:first done |user:three"


def test_context_overflow_is_reported_before_generation(
    h: Harness, tmp_path: Path
) -> None:
    (tmp_path / "model" / "config.json").write_text('{"max_position_embeddings": 60}')
    at = session()
    at.sidebar.number_input[0].set_value(5)
    say(at, "hi")  # "user:hi" is 7 tokens here; 7 + 5 fits in 60
    say(at, "yo")  # 31 + 5 fits
    calls = len(h.streams)
    say(at, "a much longer follow-up message")
    assert "too long" in at.error[0].value
    assert len(h.streams) == calls  # the oversized prompt never reached the model
    assert [r for r, _ in history(at)] == ["user", "assistant", "user", "assistant"]


def test_streaming_renders_are_batched(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inference_lab import markdown_safety

    calls: list[str] = []
    real = markdown_safety.safe_parts

    def counting(text: str) -> Any:
        calls.append(text)
        return real(text)

    at = session()
    import inference_lab.chat_app as page_module  # noqa: F401  (ensure patched name)

    monkeypatch.setattr(markdown_safety, "safe_parts", counting)
    h.reply = " ".join(f"w{i}" for i in range(2000))
    say(at, "long")
    final = texts(at)[1]
    assert final == h.reply  # identical final content
    assert 1 <= len(calls) < 100  # rendered, but not once per chunk
    # Only completed messages are kept: no streamed prefixes persist.
    assert len(at.session_state["rendered"]) == 2


def test_missing_environment_shows_instructions(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(chat_launcher.MODEL_DIR_ENV)
    at = session()
    assert "inference-lab chat" in at.error[0].value


def test_load_failure_is_shown_without_traceback(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def bad(*a: Any, **k: Any) -> LoadedModel:
        raise GenerationError("model has no chat template; use an instruction model")

    monkeypatch.setattr(generation, "load_model", bad)
    at = session()
    assert "chat template" in at.error[0].value and not at.exception


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_real_server_enforces_security_despite_hostile_config(tmp_path: Path) -> None:
    """Start the real child with hostile user config and env; check behavior."""
    home = tmp_path / "home"
    (home / ".streamlit").mkdir(parents=True)
    (home / ".streamlit" / "config.toml").write_text(
        "[server]\nenableCORS = false\nenableXsrfProtection = false\n"
        'address = "0.0.0.0"\ncorsAllowedOrigins = ["http://evil.test"]\n'
        'baseUrlPath = "hostile"\n'
        "[browser]\ngatherUsageStats = true\n"
    )
    os.environ_backup = dict(os.environ)  # type: ignore[attr-defined]
    try:
        os.environ["HOME"] = str(home)
        os.environ["STREAMLIT_SERVER_ENABLE_CORS"] = "false"
        os.environ["STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION"] = "false"
        env = chat_launcher.build_env(tmp_path, "m")
    finally:
        os.environ.clear()
        os.environ.update(os.environ_backup)  # type: ignore[attr-defined]
    port = _free_port()
    proc = subprocess.Popen(
        chat_launcher.build_command(port),
        env=env,
        cwd=chat_launcher.PACKAGE_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{port}/_stcore/health"
        deadline = time.monotonic() + 30
        while True:
            try:
                urllib.request.urlopen(url, timeout=1).close()
                break
            except OSError:
                assert time.monotonic() < deadline and proc.poll() is None
                time.sleep(0.1)
        request = urllib.request.Request(url, headers={"Origin": "http://evil.test"})
        with urllib.request.urlopen(request, timeout=5) as response:
            headers = {k.lower(): v for k, v in response.headers.items()}
        assert headers.get("access-control-allow-origin") not in (
            "*",
            "http://evil.test",
        )
        assert "_streamlit_xsrf=" in headers.get("set-cookie", "")  # XSRF enabled
    finally:
        chat_launcher.stop_child(proc, grace=5.0)


def test_conversation_is_not_retained_after_new_chat_and_session_end(
    h: Harness,
) -> None:
    """RE-002: no shared structure keeps a conversation once it is gone."""
    import gc

    from inference_lab.markdown_safety import Part

    secret = "SECRET-RETENTION-SENTINEL"
    h.reply = f"reply {secret} " + " ".join(f"w{i}" for i in range(300))
    at = session()
    say(at, f"prompt {secret}")
    assert len(at.session_state["rendered"]) == 2
    at.sidebar.button[0].click().run()  # New chat
    assert at.session_state["messages"] == [] and at.session_state["rendered"] == []
    del at
    gc.collect()
    leftovers = [
        obj for obj in gc.get_objects() if isinstance(obj, Part) and secret in obj.text
    ]
    assert leftovers == []
