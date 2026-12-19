# Scenario 1: the pipeline on AWS

Before: the [setup](../../README.md#setup) is done and the email subscription is confirmed.

## Problem

A model needs five jobs in order: validate, build features, tune, train, evaluate. By hand, nobody knows which data and code gave which model, and nothing stops a bad model.

## Solution

One SageMaker pipeline runs the jobs and registers the model only if it is good enough. A person approves the version; the approval puts it on the endpoint.

| Step | Does |
|---|---|
| `Validate` | Keeps the valid rows of `raw/` |
| `Features` | Builds the training, validation and test vectors |
| `Tune` | 9 training jobs with other hyperparameters, 3 at a time |
| `Train` | One training with the best hyperparameters, on training and validation data |
| `Evaluate` | HR@10 and NDCG@10 on the test set; packs the model for the endpoint |
| `QualityGate` | HR@10 of at least 0.15 and NDCG@10 of at least 0.08? |
| `Register` | Yes: a new version in the Model Registry, `PendingManualApproval` |
| `BelowMinimums` | No: the run fails |

The first four steps are cached for 30 days: a step whose script, settings and input are unchanged is skipped.

## Commands

Upload the data of 2022 and run the pipeline, about 30 minutes:

```bash
export AWS_PROFILE=aws-e2e-mlops
python scripts/prepare_dataset.py --upload 2022
python pipeline/pipeline.py --start
```

An email arrives, "model version 1 waits for your approval", with the scores and a link. Approve the version in Studio (Models, Registered models, `e2e-mlops`) or here:

```bash
aws sagemaker update-model-package --model-approval-status Approved --model-package-arn \
  "$(aws sagemaker list-model-packages --model-package-group-name e2e-mlops \
  --query 'ModelPackageSummaryList[0].ModelPackageArn' --output text)"
```

The endpoint starts, a few minutes. Then ask it for the 10 books of a user:

```bash
sleep 60 && aws sagemaker wait endpoint-in-service --endpoint-name e2e-mlops
USER_ID=$(python -c "import pandas as pd; print(pd.read_parquet('data/processed/interactions-2022.parquet')['user_id'][0])")
aws sagemaker-runtime invoke-endpoint --endpoint-name e2e-mlops --content-type application/json \
  --cli-binary-format raw-in-base64-out --body "{\"user_id\": \"$USER_ID\"}" /dev/stdout
```

## Screens to open

| Screen | Where |
|---|---|
| The run, step by step | SageMaker AI console, Domains, `e2e-mlops`, launch Studio for `default`, Pipelines, `e2e-mlops`, Executions |
| The 9 tuning jobs | SageMaker AI console, Training, Hyperparameter tuning jobs |
| The model version | Studio, Models, Registered models, `e2e-mlops` |
| The endpoint | SageMaker AI console, Inference, Endpoints |
| The email | The inbox of the administrator |

## What remains

- The endpoint is one `ml.t2.medium` that costs until it is deleted.
- Wait for a run to end before you start the next: they share S3 folders.
- The model knows only 2022. New data needs a new version, and that version can be worse for the users: [scenario 2](../2_new_version_rollback/README.md).
