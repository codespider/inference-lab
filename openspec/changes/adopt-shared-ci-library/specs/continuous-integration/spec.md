## MODIFIED Requirements

### Requirement: Aggregate CI result
The workflow SHALL provide a job named `CI result` that depends on the Python quality and Streamlit integration jobs, runs even when they did not succeed, and succeeds only when both succeeded. It SHALL fail on any other result, including a missing or empty one, and SHALL name every unsuccessful job.

#### Scenario: Both jobs pass
- **WHEN** both required jobs succeed
- **THEN** `CI result` succeeds

#### Scenario: Streamlit integration fails
- **WHEN** the Streamlit integration job fails, is cancelled or is skipped
- **THEN** `CI result` fails and names that job

#### Scenario: Missing result
- **WHEN** a required job's result is missing or empty
- **THEN** `CI result` fails

## ADDED Requirements

### Requirement: Self-contained aggregate check
`CI result` SHALL need no checkout, dependency installation, secret or token permission, SHALL use only the `ci-result` composite action of `codespider/.github` (referenced by full commit SHA) as its single step, and SHALL time out within five minutes.

#### Scenario: Aggregate job is minimal
- **WHEN** the workflow is inspected
- **THEN** `CI result` declares empty permissions, a five-minute timeout, and a single step using the pinned `ci-result` action
