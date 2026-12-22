# Tasks

## 1. CLI and dependencies

- [ ] 1.1 Add the Apple Silicon `mlx` extra and refresh uv.lock. Check `uv sync --locked` on Linux and `uv sync --locked --extra mlx` on macOS.
- [ ] 1.2 Add the run command and help. Test no arguments, blank prompts, missing model, invalid token limits and the default of 256.
- [ ] 1.3 Check platform and imports before model access. Test missing dependencies and unsupported platforms without installing MLX in CI.

## 2. Local generation

- [ ] 2.1 Resolve directories and cached IDs, allowing downloads only on request. Test missing paths, cache misses and consent with network access blocked or mocked.
- [ ] 2.2 Format the user prompt and generate a bounded answer. Use a fake runtime to verify token limits, stdout and rejection of custom model code.
- [ ] 2.3 Handle load and generation failures. Assert exit code 1, empty stdout and helpful stderr without tracebacks or prompt contents.
- [ ] 2.4 Document a first run and offline repeat in docs/mlx.md. Check the examples against the CLI help.

## 3. Integration

- [ ] 3.1 Run the existing Python quality workflow commands and confirm the base package builds and tests without downloading weights.
- [ ] 3.2 On Apple Silicon, run the documented example with a small trusted model, then disconnect and repeat without the download flag. Record the model revision and both outcomes in the PR.
