# Proposal

## Why

The installed CLI prints a greeting. The first useful milestone is answering a single coding or research question locally on an Apple Silicon Mac, with control over when model files are downloaded.

## What Changes

- Add `inference-lab run "Explain Python generators" --model ./models/llama` for one text response from an MLX-compatible instruction model.
- Accept local directories or cached Hugging Face repositories. Allow downloads only with an explicit flag.
- Keep MLX-LM optional so the base package and Ubuntu CI continue to work.
- Defer interactive chat, HTTP serving, benchmarking, hardware inventory and engine selection.

## Capabilities

### New Capabilities

- `local-generation` covers prompt input, model selection, download consent and command output.

### Modified Capabilities

None.

## Impact

Changes the CLI, Python extras, lockfile and tests. Includes a short usage example. A real inference check requires Apple Silicon and a compatible model. No hosted inference account or background process is required.
