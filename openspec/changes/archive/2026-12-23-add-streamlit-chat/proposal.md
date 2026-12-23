# Proposal

## Why

`inference-lab run` answers one prompt and exits, so each question reloads the model and loses context. A local browser chat gives multi-turn conversations with one loaded model, started from this repository with no separate inference server.

## What Changes

- Add `inference-lab chat --model MODEL [--port N] [--download]`. It checks the port, resolves the model, starts one local Streamlit server bound to `127.0.0.1` and prints the URL. Ctrl+C or termination of the CLI stops the server and leaves no orphan process.
- Split model loading from text generation in the inference code. The loaded model is shared by all browser sessions and reused across messages and reruns. Add token streaming with a generation lock that is always released. `run` is unchanged for users.
- Add a minimal chat page titled "Inference Lab" with multi-turn history, Markdown and code rendering, a sidebar showing the model and settings (temperature, maximum output tokens) and a single New chat button. Conversation history and settings are isolated per browser session.
- Render Markdown without loading external resources: images in user messages and model replies are replaced by a visible placeholder, so no request leaves the machine unless the user clicks a link.
- Add an optional `ui` extra containing Streamlit. It resolves on Python 3.14 beside `mlx-lm` without changing any existing locked version and adds about 24 packages to `uv.lock`.
- Disable Streamlit telemetry, keep its XSRF and CORS protections, and do not log prompts or replies. Conversations stay in memory only.
- Keep the existing Python quality job on the base installation. Add a separate Streamlit integration job that installs the `ui` extra and fails if no UI test runs. Neither job needs MLX or a GPU.
- Fix mypy for base installs, where the optional `mlx_lm`, `huggingface_hub` and `streamlit` modules are absent (the current base job would fail on the `mlx_lm` imports from the previous change).
- Out of scope: authentication, persistent history, RAG or uploads, model management, benchmarks and performance dashboards, hardware detection, an OpenAI-compatible API, automatic context truncation and backend abstractions.

## Capabilities

### New Capabilities

- `browser-chat` covers launching and stopping the local chat page, conversation behavior, session isolation, generation settings, and its privacy and security constraints.

### Modified Capabilities

None. The `local-generation` main spec (archived from `add-mlx-inference`) describes `run`, whose behavior does not change.

## Impact

Changes the CLI, the generation module, Python extras, `uv.lock`, mypy configuration, CI (a new job), tests, `docs/mlx.md` and a short `README.md` mention. Real chat testing requires Apple Silicon with the `mlx` and `ui` extras and a cached model. No hosted service, container or database is needed.
