import argparse
import sys
from collections.abc import Sequence

from inference_lab import chat_launcher, generation


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer: {value!r}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inference-lab", description="Run local LLMs on your own hardware."
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    run = commands.add_parser("run", help="generate one answer from a local MLX model")
    run.add_argument("prompt", metavar="PROMPT", help="question to answer")
    run.add_argument(
        "--model",
        required=True,
        metavar="MODEL",
        help="local model directory or cached Hugging Face repository ID",
    )
    run.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=256,
        metavar="N",
        help="maximum new tokens to generate (default: 256)",
    )
    run.add_argument(
        "--download",
        action="store_true",
        help="allow fetching a Hugging Face model ID that is not cached",
    )
    chat = commands.add_parser("chat", help="chat with a local MLX model in a browser")
    chat.add_argument(
        "--model",
        required=True,
        metavar="MODEL",
        help="local model directory or cached Hugging Face repository ID",
    )
    chat.add_argument(
        "--port",
        type=_port,
        default=chat_launcher.DEFAULT_PORT,
        metavar="N",
        help=f"port on 127.0.0.1 (default: {chat_launcher.DEFAULT_PORT})",
    )
    chat.add_argument(
        "--download",
        action="store_true",
        help="allow fetching a Hugging Face model ID that is not cached",
    )
    return parser


def _port(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"must be a TCP port (1-65535): {value!r}")
    return number


def _error(message: object) -> int:
    print(f"inference-lab: error: {message}", file=sys.stderr)
    return 1


def _chat(args: argparse.Namespace) -> int:
    runtime: generation.Runtime | None = None
    try:
        generation.check_platform()
        generation.check_chat_dependencies()
        runtime = generation.load_runtime()
        if not chat_launcher.port_available(args.port):
            raise generation.GenerationError(
                f"port {args.port} is already in use; choose another with --port"
            )
        directory = generation.prepare_model(args.model, args.download, runtime)
    except generation.GenerationError as exc:
        return _error(exc)
    finally:
        if runtime is not None:
            runtime.close()  # only used for resolution; the server loads its own
    url = f"http://{chat_launcher.HOST}:{args.port}"

    def ready() -> None:
        print(f"Inference Lab chat: {url} (Ctrl+C to stop)", file=sys.stderr)

    try:
        code, reason = chat_launcher.run_server(
            chat_launcher.build_command(args.port),
            chat_launcher.build_env(directory, args.model),
            ready_port=args.port,
            on_ready=ready,
        )
    except chat_launcher.ServerStartError as exc:
        return _error(exc)
    if reason is None and code != 0:
        return _error(f"chat server exited with status {code}")
    return code


def _run(args: argparse.Namespace) -> int:
    runtime: generation.Runtime | None = None
    try:
        generation.check_platform()
        runtime = generation.load_runtime()
        answer = generation.generate_answer(
            args.prompt, args.model, args.max_tokens, args.download, runtime
        )
    except generation.GenerationError as exc:
        return _error(exc)
    finally:
        if runtime is not None:
            runtime.close()
    print(answer)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "chat":
        return _chat(args)
    if not args.prompt.strip():
        parser.error("PROMPT must not be blank")
    return _run(args)
