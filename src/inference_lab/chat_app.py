"""Streamlit chat page. Contains UI code only; inference lives in generation.py."""

import atexit
import contextlib
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

from inference_lab import generation
from inference_lab.chat_launcher import MODEL_DIR_ENV, MODEL_NAME_ENV
from inference_lab.markdown_safety import Part, safe_parts

DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 256
WAITING_TEXT = "Waiting for model..."
# Minimum seconds between screen updates while streaming. Chunks are still
# consumed as they arrive; only rendering is batched.
RENDER_INTERVAL = 0.1


@dataclass(frozen=True)
class _Resource:
    loaded: generation.LoadedModel
    runtime: generation.Runtime
    cleanup: Callable[[], None]


def _release(resource: _Resource) -> None:
    """Called by Streamlit when the cached model is evicted or cleared."""
    atexit.unregister(resource.cleanup)
    resource.cleanup()


@st.cache_resource(show_spinner="Loading model...", on_release=_release)
def _load(directory: str) -> _Resource:
    """Load the model once per process; shared by every browser session."""
    runtime = generation.load_runtime()
    try:
        loaded = generation.load_model(directory, False, runtime)
    except BaseException:
        runtime.close()  # a failed load must not leave a worker behind
        raise
    cleanup = generation.register_exit_cleanup(loaded, runtime)
    return _Resource(loaded, runtime, cleanup)


def _new_chat() -> None:
    st.session_state.messages = []
    st.session_state.rendered = []


def _render(slot: st.delta_generator.DeltaGenerator, parts: tuple[Part, ...]) -> None:
    with slot.container():
        for part in parts:
            if part.kind == "code":
                st.code(part.text, language=part.language or None)
            else:
                st.markdown(part.text)


def _show(role: str, parts: tuple[Part, ...]) -> None:
    with st.chat_message(role):
        _render(st.empty(), parts)


def _reply(
    loaded: generation.LoadedModel,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> tuple[str, tuple[Part, ...]] | None:
    """Stream one assistant reply; return its text and parts, or None."""
    with st.chat_message("assistant"):
        slot = st.empty()

        def on_wait() -> None:
            # Also a Streamlit checkpoint: a stopped session raises here and
            # never starts inference.
            slot.caption(WAITING_TEXT)

        def on_start() -> None:
            slot.empty()

        stream = generation.stream_reply(
            loaded,
            messages,
            max_tokens,
            temperature,
            on_wait=on_wait,
            on_start=on_start,
        )
        text = ""
        shown_at = 0.0
        try:
            # closing() releases the generation lock even if Streamlit stops
            # this script mid-stream.
            with contextlib.closing(stream):
                for chunk in stream:
                    text += chunk
                    now = time.monotonic()
                    if now - shown_at >= RENDER_INTERVAL:
                        # Streaming prefixes are processed but never cached.
                        _render(slot, safe_parts(text))
                        shown_at = now
        except generation.GenerationError as exc:
            slot.empty()
            st.error(f"{exc}. Your message was not added to the history.")
            return None
        parts = safe_parts(text)
        _render(slot, parts)
    return text, parts


def main() -> None:
    st.set_page_config(page_title="Inference Lab")
    st.title("Inference Lab")

    directory = os.environ.get(MODEL_DIR_ENV)
    if not directory:
        st.error("Start this page with `inference-lab chat --model MODEL`.")
        return
    name = os.environ.get(MODEL_NAME_ENV, directory)
    try:
        loaded = _load(directory).loaded
    except generation.GenerationError as exc:
        st.error(str(exc))
        return

    state = st.session_state
    state.setdefault("messages", [])
    # Processed parts of completed messages, parallel to ``messages``. Kept in
    # this session only, so it goes away with the session or New chat.
    state.setdefault("rendered", [])
    state.setdefault("temperature", DEFAULT_TEMPERATURE)
    state.setdefault("max_tokens", DEFAULT_MAX_TOKENS)

    with st.sidebar:
        st.subheader("Model")
        st.text(name)
        st.subheader("Settings")
        st.slider("Temperature", 0.0, 2.0, step=0.05, key="temperature")
        st.number_input(
            "Maximum output tokens", min_value=1, max_value=8192, key="max_tokens"
        )
        st.button("New chat", on_click=_new_chat)

    if len(state.rendered) != len(state.messages):
        state.rendered = [safe_parts(m["content"]) for m in state.messages]
    for message, parts in zip(state.messages, state.rendered, strict=True):
        _show(message["role"], parts)

    prompt = st.chat_input("Message")
    if not prompt:
        return
    # A turn is committed only when the reply completes: an interrupted or
    # failed reply leaves the history exactly as it was.
    user = {"role": "user", "content": prompt}
    user_parts = safe_parts(prompt)
    _show("user", user_parts)
    reply = _reply(loaded, [*state.messages, user], state.max_tokens, state.temperature)
    if reply is not None:
        text, parts = reply
        state.messages.extend([user, {"role": "assistant", "content": text}])
        state.rendered.extend([user_parts, parts])


main()
