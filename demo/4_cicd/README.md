# Scenario 4: CI/CD

Before: [scenario 3](../3_data_drift/README.md) is done and its run has ended.

## Problem

Until now a person ran `pipeline/pipeline.py` from a laptop. The pipeline on AWS can differ from the code on `main`, a change can reach AWS without a test, and the laptop holds credentials that can do much more than start a run.

## Solution

| Workflow | Starts | Does |
|---|---|---|
| `CI` | Every push to `main`, every pull request | `ruff check .` and `pytest` |
| `Pipeline` | When `CI` passed on a push to `main` that changed `pipeline/`, or by hand | Updates the pipeline on SageMaker, starts a run, waits. Green only if the run succeeds |

`Pipeline` signs in to AWS with OIDC as the role `e2e-mlops-github-actions`: GitHub stores no AWS secrets, and the role can only update the pipeline, start a run and read its result.

## Commands

Tell the workflow which role to assume, once, and turn it on:

```bash
export AWS_PROFILE=aws-e2e-mlops
gh variable set AWS_ROLE_ARN --repo <owner>/<repo> --body "$(aws cloudformation describe-stacks \
  --stack-name e2e-mlops --query "Stacks[0].Outputs[?OutputKey=='GitHubActionsRoleArn'].OutputValue" --output text)"
gh workflow enable pipeline.yml
```

Change something in `pipeline/`. For example, let the tuning try more epochs: in `pipeline/pipeline.py`, change `IntegerParameter(5, 15)` to `IntegerParameter(5, 20)`. Then:

```bash
git commit -am "Let the tuning try up to 20 epochs"
git push
gh run watch   # follow one run in the terminal: choose CI, and when it is green run it again for Pipeline
```

`CI` runs, then `Pipeline`. `Validate` and `Features` are skipped (cached), `Tune` and the steps after it run again, about 25 minutes. An email arrives: a fourth version waits for approval.

## Screens to open

| Screen | Where |
|---|---|
| `CI`, then `Pipeline` starting on its own | GitHub, Actions |
| The sign-in without a secret, the steps, the scores | GitHub, Actions, Pipeline, the run, the job `pipeline` |
| Two steps skipped, the others running | Studio, Pipelines, `e2e-mlops`, Executions |

## What remains

- A change outside `pipeline/` starts no run. `infra/template.yaml` is still deployed by hand.
- A person still approves every version, on purpose: it is the last check before the users see a model.
- Delete the endpoint when you are done: see [Clean up](../../README.md#clean-up-delete-everything).
