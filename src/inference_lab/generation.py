"""Local generation with MLX-LM (Apple Silicon only)."""

import atexit
import gc
import importlib.util
import json
import platform
import queue
import re
import sys
import threading
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ID = re.compile(r"[\w.-]+(/[\w.-]+)?")
_INSTALL_HINT = "install the optional runtime with: uv sync --extra mlx"
# Config keys that declare a model's context window, most specific first.
_CONTEXT_KEYS = (
    "max_position_embeddings",
    "max_sequence_length",
    "seq_length",
    "n_positions",
    "max_seq_len",
)
_WAIT_INTERVAL = 0.2


class GenerationError(Exception):
    """A user-facing failure; the message is safe to print."""


class RuntimeClosedError(GenerationError):
    """The model runtime was shut down."""


def _drop(refs: list[Any]) -> None:
    refs.clear()


def _noop() -> None:
    return None


@dataclass(frozen=True)
class Runtime:
    """The MLX-LM and Hugging Face operations the CLI depends on.

    ``release`` disposes of the given model references and frees cached
    memory; ``close`` stops the runtime for good. Both must be idempotent.
    """

    snapshot: Callable[[str, bool], str]
    load: Callable[[str], tuple[Any, Any]]
    # (model, tokenizer, prompt token ids, max new tokens, temperature)
    stream: Callable[[Any, Any, list[int], int, float], Iterator[str]]
    release: Callable[[list[Any]], None] = _drop
    close: Callable[[], None] = _noop


class LoadedModel:
    """A loaded model, its runtime and the lock that serializes generation."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        directory: Path,
        runtime: Runtime,
        context_limit: int | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.directory = directory
        self.runtime = runtime
        self.context_limit = context_limit
        self.lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closing = False  # no new generations; dispose when the lock is free
        self._closed = False  # references released
        self._close_runtime = False

    @property
    def closed(self) -> bool:
        """True once closing has started; new generations are refused."""
        return self._closing or self._closed

    @property
    def disposed(self) -> bool:
        return self._closed

    def is_generating(self) -> bool:
        return self.lock.locked()

    def close(self, timeout: float = 10.0, *, close_runtime: bool = False) -> bool:
        """Dispose of the model exactly once, never during a generation.

        Waits up to ``timeout`` for an active generation. If it is still
        running, disposal is deferred to that generation, which performs it
        when it finishes; this returns False. With ``close_runtime`` the
        runtime is stopped right after disposal, whenever that happens.
        """
        with self._close_lock:
            self._close_runtime = self._close_runtime or close_runtime
            already = self._closed
            self._closing = True
        if already:
            if close_runtime:
                self.runtime.close()
            return True
        if not self.lock.acquire(timeout=timeout):
            return False
        try:
            self._dispose()
        finally:
            self.lock.release()
        return True

    def _dispose(self) -> None:
        """Release references; the caller must hold ``self.lock``."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            refs = [self.model, self.tokenizer]
            self.model = None
            self.tokenizer = None
            close_runtime = self._close_runtime
        try:
            self.runtime.release(refs)
        except RuntimeClosedError:
            refs.clear()
        finally:
            if close_runtime:
                self.runtime.close()

    def _finish_generation(self) -> None:
        """Handle deferred disposal and release the generation lock."""
        with self._close_lock:
            if not self._closing:
                # A close request must see a free lock or an owner that will
                # dispose. Don't let it register between this check and unlock.
                self.lock.release()
                return
        try:
            self._dispose()
        finally:
            self.lock.release()


def close_all(loaded: LoadedModel | None, runtime: Runtime) -> None:
    """Release a model (if any), then stop its runtime.

    If a generation is still running, both happen when it finishes.
    """
    if loaded is None or loaded.runtime is not runtime:
        try:
            if loaded is not None:
                loaded.close()
        finally:
            runtime.close()
        return
    loaded.close(close_runtime=True)


def register_exit_cleanup(loaded: LoadedModel, runtime: Runtime) -> Callable[[], None]:
    """Close the model and runtime at interpreter exit; returns the hook."""

    def cleanup() -> None:
        close_all(loaded, runtime)

    atexit.register(cleanup)
    return cleanup


_DONE = object()
_STOP = object()


class ThreadWorker:
    """Run calls, and generator steps, on one dedicated thread.

    MLX arrays are bound to the thread that created them, so a model loaded on
    one thread cannot be used from another ("There is no Stream(gpu, N) in
    current thread"). Streamlit runs every rerun on a different thread, so all
    MLX work goes through one worker. The thread starts on first use and ends
    with ``shutdown()``.
    """

    def __init__(self, name: str = "mlx-worker") -> None:
        self._name = name
        self._tasks: queue.Queue[tuple[Any, queue.Queue[Any] | None]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._state = threading.Lock()
        self._closed = False

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        while True:
            fn, box = self._tasks.get()
            if fn is _STOP:
                return
            assert box is not None
            try:
                box.put((True, fn()))
            except BaseException as exc:  # noqa: BLE001 - forwarded to the caller
                box.put((False, exc))

    def call(self, fn: Callable[[], Any]) -> Any:
        box: queue.Queue[Any] = queue.Queue(1)
        with self._state:
            if self._closed:
                raise RuntimeClosedError("the model runtime has been shut down")
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name=self._name, daemon=True
                )
                self._thread.start()
            self._tasks.put((fn, box))
        ok, value = box.get()
        if not ok:
            raise value
        return value

    def iterate(self, factory: Callable[[], Iterator[str]]) -> Iterator[str]:
        """Yield items from ``factory()``, advancing it only on the worker."""
        it = self.call(lambda: iter(factory()))
        try:
            while True:
                item = self.call(lambda: next(it, _DONE))
                if item is _DONE:
                    return
                yield item
        finally:
            try:
                self.call(lambda: it.close() if hasattr(it, "close") else None)
            except RuntimeClosedError:
                pass

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop the thread after queued work; safe to call more than once."""
        with self._state:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
            if thread is not None:
                self._tasks.put((_STOP, None))
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)


def check_platform() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise GenerationError(
            "local generation requires Apple Silicon macOS (darwin/arm64); "
            f"this machine is {sys.platform}/{platform.machine()}"
        )


def check_chat_dependencies() -> None:
    """Verify the chat UI packages are installed without importing them."""
    for module in ("streamlit", "markdown_it"):
        if importlib.util.find_spec(module) is None:
            raise GenerationError(
                f"the chat UI is not installed ({module}); "
                "install it with: uv sync --extra mlx --extra ui"
            )


def load_runtime() -> Runtime:
    """Import MLX-LM lazily so help and base installs never need it."""
    try:
        import huggingface_hub
        import mlx_lm
    except ImportError as exc:
        raise GenerationError(
            f"MLX runtime is not installed ({exc.name}); {_INSTALL_HINT}"
        ) from exc

    worker = ThreadWorker()

    def snapshot(repo_id: str, download: bool) -> str:
        return huggingface_hub.snapshot_download(repo_id, local_files_only=not download)

    def load(path: str) -> tuple[Any, Any]:
        def work() -> tuple[Any, Any]:
            loaded = mlx_lm.load(path, trust_remote_code=False)
            return loaded[0], loaded[1]

        return worker.call(work)  # type: ignore[no-any-return]

    def stream(
        model: Any,
        tokenizer: Any,
        prompt: list[int],
        max_tokens: int,
        temperature: float,
    ) -> Iterator[str]:
        from mlx_lm.sample_utils import make_sampler

        def texts() -> Iterator[str]:
            sampler = make_sampler(temp=temperature)
            for response in mlx_lm.stream_generate(
                model, tokenizer, prompt, max_tokens=max_tokens, sampler=sampler
            ):
                yield response.text

        return worker.iterate(texts)

    def release(refs: list[Any]) -> None:
        import mlx.core

        def work() -> None:
            # The last references are dropped on the thread that owns them.
            refs.clear()
            gc.collect()
            mlx.core.clear_cache()

        worker.call(work)

    return Runtime(
        snapshot=snapshot,
        load=load,
        stream=stream,
        release=release,
        close=worker.shutdown,
    )


def _looks_like_path(model: str) -> bool:
    return model.startswith((".", "/", "~")) or not _REPO_ID.fullmatch(model)


def resolve_model(model: str, download: bool, runtime: Runtime) -> Path:
    """Return a local model directory, downloading only when requested."""
    try:
        candidate = Path(model).expanduser()
    except RuntimeError as exc:
        raise GenerationError(
            f"cannot resolve the home directory in model path: {model}"
        ) from exc
    if candidate.is_dir():
        return candidate
    if _looks_like_path(model):
        raise GenerationError(f"model directory not found: {model}")
    try:
        return Path(runtime.snapshot(model, download))
    except Exception as exc:
        if download:
            raise GenerationError(
                f"could not download model {model!r} ({type(exc).__name__})"
            ) from exc
        raise GenerationError(
            f"model {model!r} is not available locally; "
            "pass --download to fetch it from Hugging Face"
        ) from exc


def _read_config(directory: Path) -> dict[str, Any]:
    try:
        config = json.loads((directory / "config.json").read_text())
    except (OSError, ValueError) as exc:
        raise GenerationError(
            f"cannot read config.json in {directory}; is this an MLX model directory?"
        ) from exc
    if not isinstance(config, dict):
        raise GenerationError(f"config.json in {directory} is not a JSON object")
    return config


def _reject_remote_code(directory: Path, config: dict[str, Any]) -> None:
    if "auto_map" in config:
        raise GenerationError(
            "model requires custom repository code, which is not supported"
        )
    if config.get("model_file"):
        raise GenerationError(
            "model requires a custom architecture file (model_file), "
            "which is not supported"
        )
    try:
        tokenizer_config = json.loads((directory / "tokenizer_config.json").read_text())
    except OSError, ValueError:
        return
    if isinstance(tokenizer_config, dict) and "auto_map" in tokenizer_config:
        raise GenerationError(
            "model tokenizer requires custom repository code, which is not supported"
        )


def context_limit(config: dict[str, Any]) -> int | None:
    """The context window a model config declares, or None if it declares none."""
    sources = [config]
    if isinstance(config.get("text_config"), dict):
        sources.append(config["text_config"])
    for source in sources:
        for key in _CONTEXT_KEYS:
            value = source.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def prepare_model(model: str, download: bool, runtime: Runtime) -> Path:
    """Resolve a model to a local directory and apply the remote-code guardrail."""
    directory = resolve_model(model, download, runtime)
    _reject_remote_code(directory, _read_config(directory))
    return directory


def load_model(model: str, download: bool, runtime: Runtime) -> LoadedModel:
    """Resolve and load a model once; reuse the result for many generations.

    The caller owns ``runtime`` and must close it, including when this fails.
    """
    directory = prepare_model(model, download, runtime)
    limit = context_limit(_read_config(directory))
    try:
        loaded_model, tokenizer = runtime.load(str(directory))
    except Exception as exc:
        raise GenerationError(
            f"failed to load model from {directory} ({type(exc).__name__}): "
            "files may be missing or incompatible"
        ) from exc
    if not getattr(tokenizer, "chat_template", None):
        runtime.release([loaded_model, tokenizer])
        raise GenerationError("model has no chat template; use an instruction model")
    return LoadedModel(loaded_model, tokenizer, directory, runtime, limit)


def encode_prompt(tokenizer: Any, prompt: str) -> list[int]:
    """Tokenize a templated prompt exactly as MLX-LM would for a string.

    MLX-LM adds special tokens unless the prompt already starts with the BOS
    token. Encoding here once, and generating from these ids, guarantees the
    context check counts the sequence that is actually run.
    """
    bos = getattr(tokenizer, "bos_token", None)
    add_special_tokens = bos is None or not prompt.startswith(bos)
    return list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))


def _check_context(loaded: LoadedModel, used: int, max_tokens: int) -> None:
    if loaded.context_limit is None:
        return
    if used + max_tokens > loaded.context_limit:
        raise GenerationError(
            f"the conversation is too long for this model: {used} prompt tokens "
            f"plus up to {max_tokens} new tokens exceeds its context of "
            f"{loaded.context_limit} tokens; start a new chat or lower the "
            "maximum output tokens"
        )


def stream_reply(
    loaded: LoadedModel,
    messages: Sequence[dict[str, str]],
    max_tokens: int,
    temperature: float,
    *,
    on_wait: Callable[[], None] | None = None,
    on_start: Callable[[], None] | None = None,
) -> Generator[str]:
    """Yield reply text for a conversation, one generation at a time.

    Nothing happens until iteration starts. If another generation holds the
    model, ``on_wait`` is called about every 0.2 s while waiting; it may raise
    to cancel the request. ``on_start`` is called once the model is ours and
    before any inference work, and may also raise. The lock is released in
    ``finally``, so completion, errors, cancellation and ``close()`` all
    release it.
    """
    acquired = False
    try:
        if loaded.closed:  # closing: refuse instead of queueing behind it
            raise GenerationError("the model has been unloaded")
        acquired = loaded.lock.acquire(blocking=False)
        while not acquired:
            if on_wait is not None:
                on_wait()
            if loaded.closed:
                raise GenerationError("the model has been unloaded")
            acquired = loaded.lock.acquire(timeout=_WAIT_INTERVAL)
        if on_start is not None:
            on_start()
        if loaded.closed:
            raise GenerationError("the model has been unloaded")
        try:
            prompt = loaded.tokenizer.apply_chat_template(
                list(messages), add_generation_prompt=True, tokenize=False
            )
            tokens = encode_prompt(loaded.tokenizer, prompt)
            _check_context(loaded, len(tokens), max_tokens)
            yield from loaded.runtime.stream(
                loaded.model, loaded.tokenizer, tokens, max_tokens, temperature
            )
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError(f"generation failed ({type(exc).__name__})") from exc
    finally:
        if acquired:
            loaded._finish_generation()


def generate_answer(
    prompt: str, model: str, max_tokens: int, download: bool, runtime: Runtime
) -> str:
    """Resolve, load and run the model for one prompt; return the answer."""
    loaded = load_model(model, download, runtime)
    try:
        messages = [{"role": "user", "content": prompt}]
        return "".join(stream_reply(loaded, messages, max_tokens, 0.0))
    finally:
        loaded.close()
