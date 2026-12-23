# Design

## Context

The console script calls `inference_lab:main`. The current smoke test checks for nonempty stdout. CI uses Python 3.14 on Ubuntu and syncs the base environment with a universal uv lockfile.

## Goals / Non-Goals

Keep argument parsing and model selection testable on Linux. Exercise real generation on macOS. Defer a backend interface until another engine needs one.

## Decisions

- Keep the entry point and use argparse for one subcommand. Show usage in place of the bootstrap greeting. A CLI framework would add a runtime dependency for one command.
- Add a platform-marked `mlx` extra for MLX-LM and the Hub client. Import them only after validating arguments and platform. Eager imports would break help and Linux CI.
- Resolve an existing directory first. Treat explicit filesystem paths as paths even when missing. For a repository ID, request a local snapshot unless the user opts into downloading. Pass only the resolved directory to MLX-LM. Avoid implicit loader downloads and keep remote code disabled.
- Format one user message through the instruction model's chat template and generate with a bounded token count. Buffer the response so a failed run cannot leave partial stdout. Route diagnostics to stderr.

## Risks / Trade-offs

- Native dependency compatibility → verify the lock on Linux and run the optional extra on Apple Silicon with Python 3.14.
- Download size and untrusted assets → document the model source and use a small trusted instruction model for manual testing. Keep weights outside Git.
- CLI prompts can appear in shell history → use non-sensitive examples. Private stdin input can follow later.
