# browser-chat Specification

## Purpose

Let a user hold a multi-turn conversation with a local model in a browser, served from their own machine.

## Requirements

### Requirement: Launch local chat
On Apple Silicon macOS with the `mlx` and `ui` extras installed, `chat --model MODEL` SHALL resolve the model, start one local chat server explicitly bound to `127.0.0.1` and print its URL once the server answers requests. The port SHALL default to 8501 and accept a valid TCP port via `--port`. The command MUST NOT require or start a separate inference server, database or other background service.

#### Scenario: Start with a cached model
- **WHEN** a user runs `chat --model` with a local directory or cached repository ID
- **THEN** the page is reachable at `http://127.0.0.1:<port>` and the only process added is the chat server owned by the CLI

#### Scenario: Custom port
- **WHEN** the user passes `--port 8600`
- **THEN** the page is served on port 8600 and bound only to the loopback interface

#### Scenario: Occupied port
- **WHEN** the requested port is already in use
- **THEN** the command exits with code 1 before resolving or downloading a model, names the port and suggests `--port`, and starts no server

#### Scenario: Invalid arguments
- **WHEN** the model is omitted or the port is not a valid TCP port
- **THEN** the CLI reports usage on stderr and exits with code 2 before any other check

### Requirement: Help and runtime requirements
`chat --help` and the base help output SHALL work on any installation without importing MLX or Streamlit. Running a chat SHALL require Apple Silicon macOS and both the `mlx` and `ui` extras, and SHALL otherwise exit with code 1 naming the platform requirement or install step before any download.

#### Scenario: Help on a base installation
- **WHEN** a user on Linux with no extras runs the CLI with no arguments, `--help` or `chat --help`
- **THEN** the CLI exits successfully and prints usage, including the `chat` command and its options

#### Scenario: Missing runtime
- **WHEN** a valid `chat` is requested on an unsupported platform or without the `mlx` or `ui` extra
- **THEN** the command exits with code 1 and names the requirement or install step before any download or server start

### Requirement: Model guardrails
`chat` SHALL apply the same model resolution rules as `run`, before any server starts. Downloads SHALL occur only with `--download` and a Hugging Face model ID. The CLI MUST refuse models requiring remote code execution or a custom architecture file, for the model or its tokenizer, and MUST keep prompts local. A model path that cannot be expanded (such as an unknown `~user`) SHALL be reported as a model error, not a crash.

#### Scenario: Cold cache
- **WHEN** the model is not available locally and `--download` is absent
- **THEN** the command exits with code 1 without network access, no server starts, and stderr explains how to opt in

#### Scenario: Unsupported model
- **WHEN** a model's configuration requests custom repository code (`auto_map` in its model or tokenizer configuration) or a custom architecture file (`model_file`)
- **THEN** the command exits with code 1 and no server starts

#### Scenario: Unexpandable model path
- **WHEN** the model path starts with `~user` for a user that does not exist
- **THEN** the command exits with code 1 with a model path error, no traceback, no download and no server

### Requirement: Conversation
The page SHALL be titled "Inference Lab" and let the user exchange multiple turns with the model. Each reply SHALL be generated from the full conversation using the model's chat template, shown incrementally as it is produced, and rendered as Markdown with highlighted code blocks. History SHALL live only in memory and MUST NOT be written to disk.

#### Scenario: Follow-up question
- **WHEN** the user sends a second message in the same conversation
- **THEN** the reply is generated from both earlier turns and the model is not reloaded

#### Scenario: Streaming reply
- **WHEN** the model is generating
- **THEN** partial text appears before generation finishes and the completed reply joins the history

### Requirement: Conversation integrity
A turn SHALL be added to the history only when its reply completes. The conversation MUST NOT be truncated automatically. When the model declares a context size, a conversation whose prompt plus the maximum output tokens exceeds it SHALL be refused before generation. The prompt SHALL be counted with exactly the tokens that are generated from.

#### Scenario: Context overflow
- **WHEN** the model declares a context size and the templated conversation plus the maximum output tokens exceeds it
- **THEN** the page shows a short error naming the sizes, the model is not run, nothing is truncated, and the earlier history remains

#### Scenario: Prompt at the limit
- **WHEN** the templated conversation plus the maximum output tokens equals the declared context size, including for tokenizers that add or already contain a BOS token
- **THEN** the reply is generated, and the tokens counted are the tokens given to the model

#### Scenario: Generation failure
- **WHEN** generation fails
- **THEN** the page shows a short error without a traceback or message text, and the earlier history remains

#### Scenario: Interrupted reply
- **WHEN** a reply is interrupted after it started, by a new message, a setting change, New chat or a closed tab
- **THEN** neither the user message nor the partial reply is added to the history, and the next prompt alternates user and assistant turns

### Requirement: Controls and settings
The sidebar SHALL show the active model and let the user set temperature and maximum output tokens, with defaults of 0.7 and 256. It SHALL provide exactly one conversation control, New chat, which clears the conversation and keeps the current settings. A setting change SHALL apply from the next message.

#### Scenario: New chat
- **WHEN** the user changes the temperature and then selects New chat
- **THEN** the history is empty and the changed temperature and token limit remain

### Requirement: Session isolation
The loaded model SHALL be shared by all browser sessions of one `chat` process, while each session's conversation history and generation settings SHALL be private to it. No session MAY read or affect another session's history or settings. Generation requests from different sessions SHALL run one at a time.

#### Scenario: Two sessions
- **WHEN** two browser sessions send different messages and change different settings
- **THEN** each sees only its own history and settings, and the model is loaded once

#### Scenario: Simultaneous requests
- **WHEN** both sessions send a message at the same time
- **THEN** both receive complete replies, one after the other

#### Scenario: Waiting for another session
- **WHEN** a session sends a message while another session is generating
- **THEN** whichever session has to wait shows "Waiting for model..." until generation starts, then streams the reply, with no queue position or cancel control

#### Scenario: Cancelled while waiting
- **WHEN** a waiting session is closed or rerun before its turn
- **THEN** it never starts inference for that request, and other sessions do not wait for it

#### Scenario: Interrupted generation
- **WHEN** a generation fails, is interrupted by a new request or the browser disconnects, or its session is cancelled
- **THEN** the generation lock is released and another session can generate immediately

### Requirement: Privacy and security
The page MUST NOT send usage statistics, load remote assets, call any external inference API or log prompts or replies. Streamlit's XSRF and CORS protections SHALL be enforced and cross-origin access limited to the page itself, regardless of the user's Streamlit configuration files or environment. After the model is cached, the whole flow SHALL work with the network disconnected.

#### Scenario: Offline operation
- **WHEN** the model is cached and the network is disconnected
- **THEN** the chat page loads and conversations work, and the server process opens no connection other than to loopback

#### Scenario: Hostile Streamlit configuration
- **WHEN** the user's Streamlit configuration or environment disables CORS or XSRF protection, allows other origins or binds to all interfaces
- **THEN** the chat server still binds to `127.0.0.1` at the root path, keeps XSRF and CORS protection on and does not grant access to other origins

#### Scenario: Telemetry and logs
- **WHEN** the chat server runs
- **THEN** Streamlit usage statistics are disabled and neither the terminal output nor any log contains prompts or replies

### Requirement: Conversation retention and local readiness
No structure shared between sessions MAY retain message text; a session's conversation SHALL become unreachable when New chat is selected or the session ends. The CLI's readiness check SHALL connect directly to the local server, ignoring proxy settings and redirects.

#### Scenario: No retained conversations
- **WHEN** a session selects New chat or ends
- **THEN** no shared cache or other structure still holds its messages

#### Scenario: Proxy settings
- **WHEN** `HTTP_PROXY` or similar variables are set
- **THEN** the readiness check still talks only to the local server and the command starts normally

### Requirement: Safe Markdown rendering
Rendered Markdown, in user messages and model replies alike, MUST NOT cause the browser to fetch external resources. Images, including reference-style images, SHALL NOT be loaded, during streaming or after, and SHALL be replaced by a placeholder showing the alt text and address as plain text. Ordinary Markdown, links the user must click and highlighted code blocks SHALL keep working, and image-like text inside code SHALL look unchanged.

#### Scenario: External image in a reply
- **WHEN** a model reply or a user message contains a Markdown image pointing to an external address
- **THEN** no request to that address is made and a placeholder is shown instead

#### Scenario: Reference-style image
- **WHEN** a message contains `![alt][ref]`, `![alt][]` or `![alt]` with a matching link definition
- **THEN** the placeholder shows the alt text and the defined address, and ordinary links using the same definition still work

#### Scenario: Definitions across code blocks
- **WHEN** a link or image and its definition are separated by a code block
- **THEN** the link still works and the image placeholder shows the full defined address

#### Scenario: Markdown that splits code spans
- **WHEN** a message places image syntax where it could be mistaken for code, such as a backtick that a heading or blank line separates from its closing backtick
- **THEN** no image is loaded

#### Scenario: Windows line endings
- **WHEN** a message uses CRLF or CR line endings around code fences and images
- **THEN** no image is loaded and code blocks are recognized as with LF

#### Scenario: Code containing image syntax
- **WHEN** a code block or code span contains text that looks like a Markdown image
- **THEN** it is displayed unchanged

#### Scenario: Ordinary Markdown
- **WHEN** a reply contains headings, lists, links and a fenced code block
- **THEN** they render normally and the code block is highlighted

### Requirement: Process lifecycle
The chat server SHALL be owned by the `chat` command. Ctrl+C, termination of the CLI, a crash of the server or the loss of the CLI process SHALL end the server and leave no orphan process. When the server exits normally, or the loaded model is evicted, its model resources and inference thread SHALL be released, but never while a generation is still using them. A failed model load SHALL NOT leave resources behind.

#### Scenario: Ctrl+C
- **WHEN** the user presses Ctrl+C in the terminal running `chat`
- **THEN** the server stops, the command exits and no related process remains

#### Scenario: Terminated CLI
- **WHEN** the `chat` command receives SIGTERM or SIGHUP, or is killed without a chance to clean up
- **THEN** the server process also exits

#### Scenario: Unresponsive server
- **WHEN** the server does not stop after being asked to
- **THEN** the CLI forcibly ends it after a short grace period before exiting

#### Scenario: Server fails to start
- **WHEN** the server process cannot be created or exits during startup
- **THEN** the command exits with code 1 and a short diagnostic without a traceback, and no URL is printed

#### Scenario: Server never becomes ready
- **WHEN** the server process runs but does not answer its health check within the startup timeout
- **THEN** the CLI stops it and exits with code 1 and a short diagnostic, and no URL is printed

#### Scenario: Cleanup during generation
- **WHEN** the model is closed or evicted while a reply is being generated
- **THEN** new requests are refused at once, and the model and inference thread are released only after that generation ends

#### Scenario: Repeated failed loads
- **WHEN** model loading fails and the page is reloaded several times
- **THEN** no inference thread or model resource from the failed attempts remains

### Requirement: Existing commands and base install
`run` and the usage output SHALL behave as before, and the base installation without extras SHALL keep working.

#### Scenario: Run unchanged
- **WHEN** a user invokes `run` as before
- **THEN** its output, options and exit codes are the same as before this change
