# Tasks

## 1. Specification

- [x] 1.1 Write the proposal and the new `continuous-integration` spec and verify with `openspec validate standardise-ci-quality-gate --strict`

## 2. Workflow

- [x] 2.1 Add workflow-level concurrency (per-pull-request group, `cancel-in-progress` only for `pull_request`); verify with `actionlint` and by evaluating the expressions for two commits on one PR, two PRs, same-named fork branches and two `main` pushes
- [x] 2.2 Add the `ci-result` job (`needs: [quality, streamlit-ui]`, `if: ${{ always() }}`, `permissions: {}`, 5-minute timeout); run its step script verbatim against success, failure, cancelled, skipped, null, missing, empty and unexpected fixtures and confirm only success passes and failures name the job
- [x] 2.3 Run the existing checks locally in an isolated environment (`uv sync --locked`, `ruff check .`, `ruff format --check .`, `mypy src tests`, `pytest -q`, and with `--extra ui` the UI tests with `INFERENCE_LAB_REQUIRE_UI=1`) and `git diff --check`; confirm no application file changed

## 3. Hosted verification (after a pull request is opened)

- [ ] 3.1 Confirm the PR shows `Python quality`, `Streamlit integration` and a check named exactly `CI result`, all passing
- [ ] 3.2 Push a genuine follow-up commit while CI runs and confirm the earlier run is cancelled
