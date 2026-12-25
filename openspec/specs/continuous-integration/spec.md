# continuous-integration Specification

## Purpose

TBD - created by archiving change standardise-ci-quality-gate. Update Purpose after archive.

## Requirements

### Requirement: Required pull request verification
The CI workflow SHALL run on every pull request targeting `main` and on every push to `main`, with no path filters. It SHALL run the Python quality job (lint, format, types, tests, build) and the Streamlit integration job on GitHub-hosted Linux runners. It SHALL NOT require GPUs, MLX, model downloads, remote inference, benchmarks or repository secrets.

#### Scenario: Documentation-only pull request
- **WHEN** a pull request changes only documentation
- **THEN** both jobs and `CI result` run

#### Scenario: Pull request from a fork or Dependabot
- **WHEN** a pull request has no access to repository secrets
- **THEN** every required job can still succeed

### Requirement: Aggregate CI result
The workflow SHALL provide a job named `CI result` that depends on the Python quality and Streamlit integration jobs, runs even when they did not succeed, and succeeds only when both succeeded. It SHALL fail on any other result, including a missing or empty one, and SHALL name every unsuccessful job. It SHALL need no checkout, dependency installation, third-party action or token permission, and SHALL time out within five minutes.

#### Scenario: Both jobs pass
- **WHEN** both required jobs succeed
- **THEN** `CI result` succeeds

#### Scenario: Streamlit integration fails
- **WHEN** the Streamlit integration job fails, is cancelled or is skipped
- **THEN** `CI result` fails and names that job

#### Scenario: Missing result
- **WHEN** a required job's result is missing or empty
- **THEN** `CI result` fails

### Requirement: Superseded runs are cancelled
A newer CI run for the same pull request SHALL cancel the older in-progress or pending run. Runs SHALL be grouped by workflow, event and pull request number. Pushes to `main` and runs for different pull requests SHALL NOT cancel one another, and a cancelled, superseded run SHALL NOT count as a pass.

#### Scenario: New commit on a pull request
- **WHEN** a commit is pushed to a pull request whose previous run is still in progress
- **THEN** the previous run is cancelled and the new commit receives a full run

#### Scenario: Pushes to main
- **WHEN** two commits are pushed to `main` in quick succession
- **THEN** neither run is cancelled

#### Scenario: Forks with the same branch name
- **WHEN** two pull requests from different forks use the same branch name
- **THEN** their runs are in different concurrency groups
