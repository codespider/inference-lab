# Proposal: Adopt the shared CI library

## Why

The owner's repositories duplicated the same `CI result` aggregation script (and, in some, secret scanning, Semgrep and zizmor jobs). One public repository, `codespider/.github`, now publishes these as reusable workflows and a composite action, versioned with Git tags and pinned here by full commit SHA. Maintaining them in one place removes drift.

## What Changes

- Replace the inline aggregation script in the `CI result` job with the shared `ci-result` action, passing `required-jobs: quality streamlit-ui`.
- Add a Dependabot group so `codespider/.github` references update together.
- Unchanged: the `quality` and `streamlit-ui` jobs, MLX exclusion, Streamlit extra, `INFERENCE_LAB_REQUIRE_UI` and skipped-test check stay local.
- Add a `justfile` with the standard recipes (`sync`, `sync-ui`, `lock-check`, `lint`, `format-check`, `typecheck`, `test`, `test-ui`, `check`, `build`, `ci-checks`). The UI JUnit validation moves into `test-ui`; both jobs stay local and call these recipes.
- Unchanged: CI triggers, concurrency policy, permissions, timeouts of kept jobs, and the externally visible required check name `CI result`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `continuous-integration`: the aggregate check is implemented by a pinned shared action.

## Impact

- `.github/workflows/ci.yml` and `.github/dependabot.yml` only.
- Pins `codespider/.github` release v0.1.0 by commit SHA (da0a35cc1ec561117477b1a9f42c96869c4a75b1).
