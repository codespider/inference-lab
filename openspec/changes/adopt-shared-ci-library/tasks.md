## 1. Implementation

- [x] 1.1 Replace the aggregation script with the shared `ci-result` action
- [x] 1.2 Add the `shared-ci` Dependabot group
- [x] 1.3 Add the justfile and call its recipes from both jobs

## 2. Validation

- [x] 2.1 actionlint passes locally with a stand-in SHA

## 3. Hosted verification (after `codespider/.github` v0.1.0 is published)

- [x] 3.1 Pin the v0.1.0 release SHA (da0a35cc1ec561117477b1a9f42c96869c4a75b1)
- [x] 3.2 Confirm the PR shows `Python quality`, `Streamlit integration` and a check named exactly `CI result`, all passing (verified on PR #7, run 51839671226: all jobs and `CI result` passed)
- [ ] 3.3 Confirm a failing `streamlit-ui` makes `CI result` fail (not exercised in this repository; the shared action's failure paths were validated in the publisher pilot)
