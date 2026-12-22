import json
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from inference_lab import generation
from inference_lab.generation import (
    GenerationError,
    LoadedModel,
    Runtime,
    RuntimeClosedError,
    ThreadWorker,
    close_all,
    context_limit,
    load_model,
    prepare_model,
    resolve_model,
    stream_reply,
)


class Tok:
    chat_template = "t"

    def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
        assert kw == {"add_generation_prompt": True, "tokenize": False}
        return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    bos_token = None  # no BOS: MLX-LM semantics add special tokens

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]  # one token per character


def decode(tokens: list[int]) -> str:
    return "".join(map(chr, tokens))


def make(
    stream: Any, limit: int | None = None
) -> tuple[LoadedModel, Runtime, list[str]]:
    released: list[str] = []

    def release(refs: list[Any]) -> None:
        released.append("x")
        refs.clear()

    runtime = Runtime(
        snapshot=lambda r, d: "",
        load=lambda p: ("m", Tok()),
        stream=stream,
        release=release,
    )
    loaded = LoadedModel("m", Tok(), Path("."), runtime, limit)
    return loaded, runtime, released


def _never(*a: Any) -> Any:
    raise AssertionError("must not be called")


def _fail(*a: Any) -> Any:
    raise ZeroDivisionError


MSGS = [
    {"role": "user", "content": "a"},
    {"role": "assistant", "content": "b"},
    {"role": "user", "content": "c"},
]


def test_multi_turn_prompt_chunks_and_settings() -> None:
    seen: list[tuple[Any, ...]] = []

    def stream(m: Any, t: Any, prompt: list[int], n: int, temp: float) -> Iterator[str]:
        seen.append((decode(prompt), n, temp))
        yield from ("x", "y")

    loaded, _, _ = make(stream)
    assert list(stream_reply(loaded, MSGS, 7, 0.3)) == ["x", "y"]
    assert seen == [("user:a|assistant:b|user:c", 7, 0.3)]
    assert not loaded.is_generating()


def test_lock_held_only_while_streaming() -> None:
    def stream(*a: Any) -> Iterator[str]:
        yield "x"
        yield "y"

    loaded, _, _ = make(stream)
    gen = stream_reply(loaded, MSGS, 5, 0.0)
    assert not loaded.is_generating()  # nothing taken before iteration starts
    assert next(gen) == "x"
    assert loaded.is_generating()
    gen.close()
    assert not loaded.is_generating()


def test_lock_released_on_runtime_error() -> None:
    def stream(*a: Any) -> Iterator[str]:
        yield "x"
        raise RuntimeError("secret prompt text")

    loaded, _, _ = make(stream)
    gen = stream_reply(loaded, MSGS, 5, 0.0)
    next(gen)
    with pytest.raises(GenerationError) as exc:
        next(gen)
    assert "secret" not in str(exc.value)
    assert not loaded.is_generating()


def test_lock_released_when_consumer_raises_or_is_cancelled() -> None:
    def stream(*a: Any) -> Iterator[str]:
        yield from "abc"

    loaded, _, _ = make(stream)
    gen = stream_reply(loaded, MSGS, 5, 0.0)
    next(gen)
    with pytest.raises(KeyboardInterrupt):
        gen.throw(KeyboardInterrupt)  # interruption raised at the yield point
    assert not loaded.is_generating()

    gen = stream_reply(loaded, MSGS, 5, 0.0)
    next(gen)
    with pytest.raises(GeneratorExit):
        gen.throw(GeneratorExit)  # cancellation
    assert not loaded.is_generating()


def test_template_error_releases_lock() -> None:
    loaded, _, _ = make(lambda *a: iter(()))
    loaded.tokenizer.apply_chat_template = None
    with pytest.raises(GenerationError):
        list(stream_reply(loaded, MSGS, 5, 0.0))
    assert not loaded.is_generating()


def test_cancelled_thread_releases_lock_for_next_generation() -> None:
    proceed = threading.Event()

    def stream(*a: Any) -> Iterator[str]:
        yield "first"
        proceed.wait(5)
        yield "never"

    loaded, _, _ = make(stream)
    outcome: list[str] = []

    def worker() -> None:
        gen = stream_reply(loaded, MSGS, 5, 0.0)
        try:
            for chunk in gen:
                if chunk == "first":
                    raise RuntimeError("session cancelled")
        except RuntimeError:
            outcome.append("cancelled")
        finally:
            gen.close()

    t = threading.Thread(target=worker)
    t.start()
    t.join(5)
    assert outcome == ["cancelled"] and not loaded.is_generating()
    proceed.set()
    assert next(stream_reply(loaded, MSGS, 5, 0.0)) == "first"


def test_overlapping_streams_run_one_after_another() -> None:
    log: list[str] = []
    gate = threading.Event()
    waiting = threading.Event()

    def stream(m: Any, t: Any, tokens: list[int], *a: Any) -> Iterator[str]:
        prompt = decode(tokens)
        log.append(f"start {prompt}")
        gate.wait(5)
        log.append(f"end {prompt}")
        yield prompt

    loaded, _, _ = make(stream)
    results: list[list[str]] = []

    def run(tag: str, on_wait: Any = None) -> None:
        msgs = [{"role": "user", "content": tag}]
        results.append(list(stream_reply(loaded, msgs, 5, 0.0, on_wait=on_wait)))

    first = threading.Thread(target=run, args=("one",))
    first.start()
    while not log:
        pass
    second = threading.Thread(target=run, args=("two", waiting.set))
    second.start()
    assert waiting.wait(5)  # second is waiting, not interleaved
    assert log == ["start user:one"]
    gate.set()
    first.join(5)
    second.join(5)
    assert log == ["start user:one", "end user:one", "start user:two", "end user:two"]
    assert len(results) == 2


def test_waiting_notice_goes_to_whichever_request_loses_the_race() -> None:
    """Both requests start together; exactly the one that waits is told so."""
    barrier = threading.Barrier(2)
    release = threading.Event()
    notified: list[str] = []

    def stream(*a: Any) -> Iterator[str]:
        release.wait(5)
        yield "ok"

    loaded, _, _ = make(stream)

    def run(tag: str) -> None:
        def on_wait() -> None:
            if tag not in notified:
                notified.append(tag)
            release.set()  # let the holder finish once a waiter is seen

        barrier.wait()
        list(stream_reply(loaded, MSGS, 5, 0.0, on_wait=on_wait))

    threads = [threading.Thread(target=run, args=(t,)) for t in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(notified) == 1
    assert not loaded.is_generating()


def test_cancelled_waiting_request_never_reaches_runtime() -> None:
    calls: list[str] = []

    def stream(m: Any, t: Any, prompt: list[int], *a: Any) -> Iterator[str]:
        calls.append(decode(prompt))
        yield "x"

    loaded, _, _ = make(stream)

    class Cancelled(BaseException):
        pass

    def on_wait() -> None:
        raise Cancelled  # e.g. Streamlit's StopException after a disconnect

    assert loaded.lock.acquire()
    with pytest.raises(Cancelled):
        list(stream_reply(loaded, MSGS, 5, 0.0, on_wait=on_wait))
    loaded.lock.release()
    assert calls == [] and not loaded.is_generating()
    assert list(stream_reply(loaded, MSGS, 5, 0.0)) == ["x"]  # a third proceeds


def test_on_start_runs_before_inference_and_can_cancel() -> None:
    calls: list[str] = []

    def stream(*a: Any) -> Iterator[str]:
        calls.append("stream")
        yield "x"

    loaded, _, _ = make(stream)

    def on_start() -> None:
        calls.append("start")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        list(stream_reply(loaded, MSGS, 5, 0.0, on_start=on_start))
    assert calls == ["start"] and not loaded.is_generating()


@pytest.mark.parametrize(
    ("limit", "max_tokens", "ok"),
    [(None, 10_000, True), (40, 10, True), (35, 10, True), (34, 10, False)],
)
def test_context_limit_checked_before_generation(
    limit: int | None, max_tokens: int, ok: bool
) -> None:
    # The templated prompt "user:a|assistant:b|user:c" is 25 tokens here.
    calls: list[str] = []

    def stream(*a: Any) -> Iterator[str]:
        calls.append("stream")
        yield "x"

    loaded, _, _ = make(stream, limit)
    if ok:
        assert list(stream_reply(loaded, MSGS, max_tokens, 0.0)) == ["x"]
    else:
        with pytest.raises(GenerationError) as exc:
            list(stream_reply(loaded, MSGS, max_tokens, 0.0))
        assert "too long" in str(exc.value) and "a|" not in str(exc.value)
        assert calls == []
    assert not loaded.is_generating()


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"max_position_embeddings": 4096}, 4096),
        ({"n_positions": 1024}, 1024),
        ({"text_config": {"max_position_embeddings": 8192}}, 8192),
        ({"max_position_embeddings": True}, None),
        ({}, None),
    ],
)
def test_context_limit_from_config(
    config: dict[str, Any], expected: int | None
) -> None:
    assert context_limit(config) == expected


def test_close_is_idempotent_and_blocks_later_generation() -> None:
    loaded, _, released = make(lambda *a: iter(["x"]))
    loaded.close()
    loaded.close()
    assert released == ["x"] and loaded.model is None and loaded.closed
    with pytest.raises(GenerationError):
        list(stream_reply(loaded, MSGS, 5, 0.0))


def test_close_waits_for_active_generation() -> None:
    gate = threading.Event()

    def stream(*a: Any) -> Iterator[str]:
        yield "x"
        gate.wait(5)
        yield "y"

    loaded, _, released = make(stream)
    gen = stream_reply(loaded, MSGS, 5, 0.0)
    next(gen)
    closer = threading.Thread(target=loaded.close)
    closer.start()
    closer.join(0.3)
    assert closer.is_alive() and released == []  # still generating
    gate.set()
    assert list(gen) == ["y"]
    closer.join(5)
    assert released == ["x"]


def test_worker_runs_everything_on_one_thread() -> None:
    worker = ThreadWorker()
    names: list[str] = []

    def source() -> Iterator[str]:
        names.append(threading.current_thread().name)
        yield "a"
        names.append(threading.current_thread().name)
        yield "b"

    assert worker.call(lambda: names.append(threading.current_thread().name)) is None
    it = worker.iterate(source)
    got: list[str] = []
    for _ in range(2):
        t = threading.Thread(target=lambda: got.append(next(it)))
        t.start()
        t.join()
    assert got == ["a", "b"]
    assert len(set(names)) == 1 and names[0] == "mlx-worker"
    worker.shutdown()


def test_worker_forwards_errors_and_closes_generators() -> None:
    worker = ThreadWorker()
    closed: list[str] = []

    def source() -> Iterator[str]:
        try:
            yield "a"
            yield "b"
        finally:
            closed.append("closed")

    it = worker.iterate(source)
    assert next(it) == "a"
    it.close()  # type: ignore[attr-defined]
    assert closed == ["closed"]

    def boom() -> None:
        raise ValueError("bad")

    with pytest.raises(ValueError):
        worker.call(boom)
    assert worker.call(lambda: 1) == 1  # the worker survives errors
    worker.shutdown()


def _workers() -> int:
    return sum(t.name == "leak-probe" for t in threading.enumerate())


def test_worker_shutdown_ends_thread_and_is_idempotent() -> None:
    baseline = _workers()
    for _ in range(3):
        worker = ThreadWorker("leak-probe")
        with pytest.raises(ValueError):
            worker.call(lambda: int("x"))
        assert worker.alive
        worker.shutdown()
        worker.shutdown()
        assert not worker.alive
        with pytest.raises(RuntimeClosedError):
            worker.call(lambda: 1)
    assert _workers() == baseline
    ThreadWorker("leak-probe").shutdown()  # never started: nothing to stop


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"max_position_embeddings": 64}))
    return path


def test_load_model_reads_context_limit_and_owns_runtime(model_dir: Path) -> None:
    runtime = Runtime(lambda r, d: "", lambda p: ("m", Tok()), lambda *a: iter(()))
    loaded = load_model(str(model_dir), False, runtime)
    assert loaded.context_limit == 64 and loaded.runtime is runtime


def test_missing_chat_template_releases_loaded_model(model_dir: Path) -> None:
    class Plain:
        chat_template = None

    released: list[list[Any]] = []
    runtime = Runtime(
        lambda r, d: "",
        lambda p: ("m", Plain()),
        lambda *a: iter(()),
        release=lambda refs: released.append(list(refs)),
    )
    with pytest.raises(GenerationError, match="chat template"):
        load_model(str(model_dir), False, runtime)
    assert len(released) == 1 and released[0][0] == "m"


@pytest.mark.parametrize(
    ("config", "tokenizer_config", "message"),
    [
        ({"auto_map": {"a": "b"}}, None, "custom repository code"),
        ({"model_file": "custom.py"}, None, "model_file"),
        ({"auto_map": {}, "model_file": "x.py"}, None, "custom repository code"),
        ({}, {"auto_map": {"AutoTokenizer": "x"}}, "tokenizer"),
    ],
)
def test_remote_code_rejected_before_loading(
    model_dir: Path,
    config: dict[str, Any],
    tokenizer_config: dict[str, Any] | None,
    message: str,
) -> None:
    (model_dir / "config.json").write_text(json.dumps(config))
    if tokenizer_config is not None:
        (model_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    runtime = Runtime(lambda r, d: "", _never, lambda *a: iter(()))
    with pytest.raises(GenerationError, match=message):
        prepare_model(str(model_dir), False, runtime)


def test_invalid_home_directory_is_a_clean_error() -> None:
    runtime = Runtime(_never, _never, lambda *a: iter(()))
    with pytest.raises(GenerationError, match="home directory"):
        resolve_model("~no_such_user_239849/model", False, runtime)


def test_close_all_closes_runtime_even_if_model_close_fails() -> None:
    closed: list[str] = []
    runtime = Runtime(
        lambda r, d: "",
        lambda p: ("m", Tok()),
        lambda *a: iter(()),
        release=_fail,
        close=lambda: closed.append("runtime"),
    )
    loaded = LoadedModel("m", Tok(), Path("."), runtime)
    with pytest.raises(ZeroDivisionError):
        close_all(loaded, runtime)
    assert closed == ["runtime"]


def test_exit_cleanup_runs_at_process_exit(tmp_path: Path) -> None:
    script = tmp_path / "exit_probe.py"
    script.write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            from inference_lab.generation import (
                LoadedModel, Runtime, register_exit_cleanup,
            )

            def release(refs):
                print("released", len(refs), flush=True)
                refs.clear()

            runtime = Runtime(
                lambda r, d: "", lambda p: None, lambda *a: iter(()),
                release=release, close=lambda: print("closed", flush=True),
            )
            loaded = LoadedModel("m", "t", Path("."), runtime)
            register_exit_cleanup(loaded, runtime)
            print("exiting", flush=True)
            """
        )
    )
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True
    )
    assert result.stdout.split("\n")[:3] == ["exiting", "released 2", "closed"]


def test_generate_answer_closes_loaded_model(
    model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    released: list[str] = []
    runtime = Runtime(
        lambda r, d: "",
        lambda p: ("m", Tok()),
        lambda *a: iter(["ok"]),
        release=lambda refs: released.append("x"),
    )
    assert generation.generate_answer("hi", str(model_dir), 5, False, runtime) == "ok"
    assert released == ["x"]

    def failing(*a: Any) -> Iterator[str]:
        raise RuntimeError("boom")

    runtime = Runtime(
        lambda r, d: "",
        lambda p: ("m", Tok()),
        failing,
        release=lambda refs: released.append("y"),
    )
    with pytest.raises(GenerationError):
        generation.generate_answer("hi", str(model_dir), 5, False, runtime)
    assert released == ["x", "y"]


def test_close_at_generation_handoff_cannot_miss_disposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded, runtime, released = make(lambda *args: iter(["reply"]))
    shutdowns: list[str] = []
    loaded.runtime = Runtime(
        runtime.snapshot,
        runtime.load,
        runtime.stream,
        release=runtime.release,
        close=lambda: shutdowns.append("closed"),
    )
    finish = loaded._finish_generation

    def finish_then_close() -> None:
        # Force a nonblocking close immediately after the final disposal check.
        # Previously the generator still held the lock here and lost the close.
        finish()
        loaded.close(timeout=0, close_runtime=True)

    monkeypatch.setattr(loaded, "_finish_generation", finish_then_close)
    assert list(stream_reply(loaded, MSGS, 5, 0.0)) == ["reply"]
    assert loaded.disposed and not loaded.is_generating()
    assert released == ["x"] and shutdowns == ["closed"]


def test_close_timeout_defers_disposal_to_the_active_generation() -> None:
    """RE-001: never dispose of a model while a generation holds it."""
    gate = threading.Event()
    runtime_closed: list[str] = []

    def stream(*a: Any) -> Iterator[str]:
        yield "x"
        gate.wait(5)
        yield "y"

    loaded, runtime, released = make(stream)
    runtime = Runtime(
        runtime.snapshot,
        runtime.load,
        stream,
        release=runtime.release,
        close=lambda: runtime_closed.append("closed"),
    )
    loaded.runtime = runtime
    gen = stream_reply(loaded, MSGS, 5, 0.0)
    assert next(gen) == "x"

    close_all_result: list[str] = []
    assert loaded.close(timeout=0.01, close_runtime=True) is False
    close_all_result.append("returned")
    # Still generating: model usable and referenced, nothing released or closed.
    assert loaded.model == "m" and loaded.tokenizer is not None
    assert released == [] and runtime_closed == [] and not loaded.disposed
    assert loaded.is_generating()
    # New generations are refused while closing.
    with pytest.raises(GenerationError, match="unloaded"):
        list(stream_reply(loaded, MSGS, 5, 0.0, on_wait=lambda: None))

    gate.set()
    assert list(gen) == ["y"]  # the running generation completes normally
    assert released == ["x"] and runtime_closed == ["closed"]  # exactly once
    assert loaded.disposed and not loaded.is_generating()
    loaded.close(close_runtime=True)  # later calls do nothing more to the model
    assert released == ["x"]


def test_close_all_defers_runtime_shutdown_during_generation() -> None:
    gate = threading.Event()
    worker = ThreadWorker("defer-probe")

    def stream(*a: Any) -> Iterator[str]:
        def inner() -> Iterator[str]:
            yield "x"
            gate.wait(5)
            yield "y"

        return worker.iterate(inner)

    runtime = Runtime(
        lambda r, d: "",
        lambda p: ("m", Tok()),
        stream,
        release=lambda refs: worker.call(refs.clear),
        close=worker.shutdown,
    )
    loaded = LoadedModel("m", Tok(), Path("."), runtime)
    gen = stream_reply(loaded, MSGS, 5, 0.0)
    assert next(gen) == "x"
    closer = threading.Thread(target=lambda: close_all(loaded, runtime))
    loaded_close = loaded.close
    loaded.close = lambda timeout=10.0, **kw: loaded_close(0.05, **kw)  # type: ignore[method-assign]
    closer.start()
    closer.join(5)
    assert worker.alive  # runtime not shut down under the generation
    gate.set()
    assert list(gen) == ["y"]  # worker steps still work
    assert loaded.disposed and not worker.alive


class SpecialTok(Tok):
    """Configurable BOS behavior, counting encode calls."""

    def __init__(self, bos: str | None, template_bos: bool, extra: int) -> None:
        self.bos_token = bos  # type: ignore[assignment]
        self.template_bos = template_bos
        self.extra = extra  # special tokens added when requested
        self.encodes: list[bool] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
        text = super().apply_chat_template(messages, **kw)
        return f"{self.bos_token}{text}" if self.template_bos else text

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        self.encodes.append(add_special_tokens)
        specials = [1] * self.extra if add_special_tokens else []
        return specials + [ord(c) for c in text]


@pytest.mark.parametrize(
    ("bos", "template_bos", "extra", "expect_specials"),
    [
        ("<s>", False, 1, True),  # tokenizer adds BOS
        ("<s>", True, 1, False),  # template already starts with BOS
        (None, False, 0, True),  # no BOS token at all
        ("<s>", False, 3, True),  # several special tokens added
    ],
)
def test_counted_tokens_are_exactly_the_generated_tokens(
    bos: str | None, template_bos: bool, extra: int, expect_specials: bool
) -> None:
    """RE-004: one encoding, used for both the context check and generation."""
    tok = SpecialTok(bos, template_bos, extra)
    received: list[list[int]] = []

    def stream(m: Any, t: Any, tokens: list[int], *a: Any) -> Iterator[str]:
        received.append(tokens)
        yield "ok"

    loaded, _, _ = make(stream)
    loaded.tokenizer = tok
    prompt = tok.apply_chat_template(MSGS, add_generation_prompt=True, tokenize=False)
    expected = ([1] * extra if expect_specials else []) + [ord(c) for c in prompt]
    loaded.context_limit = len(expected) + 5  # exactly fits with max_tokens=5
    assert list(stream_reply(loaded, MSGS, 5, 0.0)) == ["ok"]
    assert received == [expected] and tok.encodes == [expect_specials]

    loaded.context_limit = len(expected) + 4  # one token short: refused
    with pytest.raises(GenerationError, match="too long"):
        list(stream_reply(loaded, MSGS, 5, 0.0))
    assert len(received) == 1
