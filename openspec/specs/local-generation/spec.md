# local-generation Specification

## Purpose

Let a user submit one prompt to a local language model and pipe the answer into another command.

## Requirements

### Requirement: Generate one answer
On Apple Silicon macOS with MLX installed, `run PROMPT --model MODEL` SHALL generate one local answer, print only the answer to stdout and exit successfully. The output limit SHALL default to 256 new tokens and accept a positive integer via `--max-tokens`.

#### Scenario: Local instruction model
- **WHEN** a user supplies a compatible local model directory and a prompt with `--max-tokens 64`
- **THEN** the CLI emits up to 64 new tokens, exits with code 0 and leaves no service running

#### Scenario: Invalid arguments
- **WHEN** the prompt is blank, the model is omitted or the token limit is invalid
- **THEN** the CLI reports usage on stderr and exits with code 2 before accessing a model

### Requirement: Explicit model downloads
The CLI SHALL use local files or cached snapshots without network access by default. Only `--download` with a Hugging Face model ID permits retrieving model files. The CLI MUST keep prompts local and refuse models requiring remote code execution.

#### Scenario: Cold cache
- **WHEN** a requested model ID is unavailable locally and the download flag is absent
- **THEN** the command exits with code 1 without network access and explains how to opt in on stderr

#### Scenario: First download and offline reuse
- **WHEN** a compatible model is fetched with `--download` and the same ID is used again without that flag
- **THEN** the second call generates locally from the cache even with the network disconnected

#### Scenario: Unsupported model
- **WHEN** a model requests execution of custom repository code
- **THEN** the CLI exits with code 1 without executing that code or producing an answer

### Requirement: Optional runtime
The base CLI SHALL remain usable without MLX. Runtime errors SHALL exit with code 1 and give an actionable diagnostic on stderr without including the prompt or a traceback.

#### Scenario: Base installation
- **WHEN** a user runs the CLI with no arguments or requests help on Linux
- **THEN** the CLI exits successfully and prints usage without loading MLX

#### Scenario: Missing runtime
- **WHEN** a valid run is requested on an unsupported platform or without MLX
- **THEN** the CLI identifies the platform requirement or missing installation step before any download

#### Scenario: Unusable files
- **WHEN** the specified directory is missing or contains incompatible weights
- **THEN** the CLI identifies the model loading problem and leaves stdout empty
