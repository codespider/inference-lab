# Standard developer interface. Run `just` to list recipes; CI runs the same ones.
# The base environment never needs MLX (Apple Silicon only): `sync-ui` adds Streamlit
# only, and the `mlx` extra is installed by hand (`uv sync --extra mlx --extra ui`).

default:
    @just --list

# Install locked base dependencies (no extras; works on any platform)
sync:
    uv sync --locked

# Install locked base dependencies plus the Streamlit UI extra
sync-ui:
    uv sync --locked --extra ui

# Re-resolve dependencies and update uv.lock
lock:
    uv lock

# Verify uv.lock is consistent with pyproject.toml
lock-check:
    uv lock --check

# Ruff lint (does not modify files)
lint:
    uv run --no-sync ruff check .

# Verify formatting (does not modify files)
format-check:
    uv run --no-sync ruff format --check .

# Apply formatting
format:
    uv run --no-sync ruff format .

# Static type checks in the base environment
typecheck:
    uv run --no-sync mypy src tests

# Static type checks with the UI extra installed (run after `just sync-ui`); a separate
# recipe because just runs a recipe only once per invocation, so `typecheck` cannot repeat
typecheck-ui:
    uv run --no-sync mypy src tests

# Tests in the base environment (UI tests skip without the ui extra)
test:
    uv run --no-sync pytest -q

# UI tests: must be collected and none skipped (run after `just sync-ui`)
test-ui:
    #!/usr/bin/env bash
    set -euo pipefail
    export INFERENCE_LAB_REQUIRE_UI=1
    xml="$(mktemp -t ui-tests.XXXXXX.xml)"
    trap 'rm -f "$xml"' EXIT
    uv run --no-sync pytest -m ui -q --junitxml="$xml"
    uv run --no-sync python -c "
    import sys
    import xml.etree.ElementTree as ET
    suite = ET.parse(sys.argv[1]).getroot().find('testsuite')
    tests, skipped = int(suite.get('tests')), int(suite.get('skipped'))
    print(f'ui tests: {tests}, skipped: {skipped}')
    assert tests > 0 and skipped == 0
    " "$xml"

# Lint, formatting, types and base tests
check: lint format-check typecheck test

# Build the sdist and wheel
build:
    uv build

# Reproduce the applicable CI checks locally (base checks, then the UI integration job)
ci-checks: lock-check sync check build sync-ui typecheck-ui test-ui
