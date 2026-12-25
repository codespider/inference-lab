# Proposal: Standardise the CI quality gate

## Why

The owner's repositories are moving to one reusable branch protection ruleset that requires a single check named `CI result`. Here the current ruleset requires only `Python quality`, so a failing Streamlit integration job does not block a merge. The CI workflow also has no concurrency policy, so every superseded pull request run keeps running to completion.

## What Changes

- Add a `CI result` job that depends on both existing jobs, `Python quality` and `Streamlit integration`, and succeeds only when both succeeded. It fails closed and names any failing job.
- Add workflow-level concurrency that cancels superseded runs of the same pull request. Pushes to `main` each get their own group and are never cancelled.
- Unchanged: triggers, both jobs and their steps, the separation between base and `ui` dependencies, type checking, `ubuntu-latest`, Python 3.14, the uv pin and action pins. No GPU, MLX, model download, remote inference or benchmark is added to CI.

## Capabilities

### New Capabilities

- `continuous-integration`: required pull request verification, its aggregate result and its cancellation policy.

### Modified Capabilities

None.

## Impact

- `.github/workflows/ci.yml` only. No application code, dependency or lockfile changes.
- Hosted: the ruleset can require `CI result` in place of `Python quality`, which makes the Streamlit integration job mandatory for merging.
