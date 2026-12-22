# Local generation with MLX

`inference-lab run` answers one prompt with an MLX-compatible instruction model
on an Apple Silicon Mac and prints only the answer to stdout.

## Install

```sh
uv sync --extra mlx
```

The base package works without this extra. On other platforms, `run` exits with
code 1 and explains the Apple Silicon requirement.

## First run (downloads the model)

Model files are fetched only when you pass `--download` with a Hugging Face
model ID. Only download models from sources you trust.

```sh
uv run inference-lab run "Explain Python generators" \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --download --max-tokens 128
```

## Repeat offline

Without `--download`, the CLI uses the local Hugging Face cache and never
touches the network. This works with the network disconnected.

```sh
uv run inference-lab run "Explain Python generators" \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

## Local directories

```sh
uv run inference-lab run "Explain Python generators" --model ./models/llama
```

Paths starting with `.`, `/` or `~` are always treated as directories.

## Options

| Option | Meaning |
| --- | --- |
| `--model MODEL` | Local directory or Hugging Face repository ID (required) |
| `--max-tokens N` | Maximum new tokens, a positive integer (default: 256) |
| `--download` | Allow fetching an uncached Hugging Face model ID |

Models that require custom repository code (`auto_map` in `config.json`) are
refused. Errors go to stderr with exit code 1; invalid arguments exit with 2.
Prompts passed as arguments may appear in your shell history.

## Browser chat

`inference-lab chat` serves a local chat page with multi-turn history and
streamed replies. It needs both extras:

```sh
uv sync --extra mlx --extra ui
uv run inference-lab chat --model mlx-community/Llama-3.2-3B-Instruct-4bit
```

The URL (default `http://127.0.0.1:8501`) is printed once the server answers.
If it does not answer within 120 seconds, the command stops it and exits with
code 1. The readiness check talks to 127.0.0.1 directly, so `HTTP_PROXY` and
similar settings do not affect it.
Press Ctrl+C in the terminal to stop. Use `--port N` to change the port. The
server only listens on 127.0.0.1. `--download` has the same meaning as for
`run`: without it the model must already be cached or be a local directory.
Models that need custom code (`auto_map` in `config.json` or
`tokenizer_config.json`, or a `model_file` architecture) are refused before the
server starts. This only blocks custom code; it does not make an arbitrary
model's files safe to load, so use models from sources you trust. No separate
inference server is needed.

- The sidebar shows the model and lets you set temperature (default 0.7) and
  maximum output tokens (default 256). New chat clears the conversation and
  keeps those settings.
- The model is loaded once and shared by all browser sessions. Each session has
  its own history and settings. If another session is generating, you see
  "Waiting for model..." until it is your turn. A session closed while waiting
  never starts generating. A generation that has already started runs until
  its next chunk before it notices it was cancelled; a long prompt prefill
  cannot be interrupted midway.
- A turn is saved only when the reply completes. If a reply fails or is
  interrupted (a new message, a settings change, New chat or a closed tab), the
  history stays exactly as it was before that message.
- Long conversations are never truncated. When the model's `config.json`
  declares its context size (for example `max_position_embeddings`), a
  conversation whose prompt plus maximum output tokens would exceed it is
  refused before generation with an error, and the history is kept. Models that
  declare no context size are not checked; an oversized conversation may then
  fail late or slow down.
- Conversations live in memory only and are never written to disk. Closing a
  tab does not erase its conversation immediately: Streamlit keeps a
  disconnected session for reconnection (about two minutes by default) before
  discarding it. Stopping the server discards everything. Nothing shared
  between sessions keeps message text: rendered messages are kept per session
  and released with New chat or when the session is discarded.
- Closing or evicting the model while a reply is being generated refuses new
  requests at once, but the model is released only after that reply ends.

### Privacy and security

- Usage statistics are disabled, and the page loads no remote assets.
- Images in messages are never fetched. They are replaced by plain text, for
  example ``Image not loaded: `alt` `address` ``. Code blocks are shown as code
  and never interpreted as Markdown. Image syntax inside inline code looks the
  same but contains an invisible word joiner (U+2060) between `!` and `[`; keep
  that in mind if you copy it.
- Links are shown as links and only open when you click them.
- CORS and XSRF protection are always on, cross-origin access is limited to
  the page itself, and the server listens on 127.0.0.1 only. These settings are
  passed on the command line and `STREAMLIT_*` environment variables are not
  inherited, so a personal `~/.streamlit/config.toml` cannot weaken them.
- Prompts and replies are not logged.

### Manual test on Apple Silicon

1. Start the chat (above), then check streaming, a follow-up question that
   depends on the first answer, and a reply with a fenced code block.
2. Change temperature, press New chat, and confirm the history is gone and the
   settings stayed.
3. Open a second browser tab: it must start empty with default settings.
   Send a long request in one tab and another in the other tab; the second tab
   shows "Waiting for model..." and then answers. Repeat, but close the waiting
   tab before its turn: the first tab's next message must not wait for it.
4. Check light and dark mode (browser or system setting).
5. Cold cache: `inference-lab chat --model mlx-community/not-cached` exits with
   code 1 and starts no server. Start two chats on one port: the second exits
   with code 1 and suggests `--port`.
6. Stop: Ctrl+C ends the command; `pgrep -fl chat_server` prints nothing. Start
   again, then `kill -9` the `inference-lab chat` process: the server exits
   within a few seconds.
7. Outbound traffic: ask for or type a message with
   `![x](http://127.0.0.1:9999/canary.png)` while `python -m http.server 9999`
   runs; the listener must see no request. Open the browser's Network panel and
   confirm every request goes to 127.0.0.1. With the server running, list its
   sockets: `lsof -nP -a -p $(pgrep -f inference_lab.chat_server) -i` shows only
   the 127.0.0.1 listener and its local clients.
8. Disconnect the network and repeat steps 1 and 2.
