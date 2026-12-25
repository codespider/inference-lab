"""Regression test: `just ci-checks` must type-check in both environments.

just runs a recipe at most once per invocation, so reusing `typecheck` after
`sync-ui` silently skipped the UI-environment type check.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("just") is None, reason="just is not installed")
def test_ci_checks_type_checks_before_and_after_installing_the_ui_extra() -> None:
    result = subprocess.run(
        ["just", "--dry-run", "ci-checks"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in result.stderr.splitlines()]
    mypy = [
        i for i, line in enumerate(lines) if line == "uv run --no-sync mypy src tests"
    ]
    sync_ui = lines.index("uv sync --locked --extra ui")
    assert len(mypy) == 2, lines
    assert mypy[0] < sync_ui < mypy[1], lines
