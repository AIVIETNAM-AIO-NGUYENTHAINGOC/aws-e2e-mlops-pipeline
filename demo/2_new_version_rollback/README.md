# Scenario 2: new data, a new version, and the way back

Before: [scenario 1](../1_pipeline/README.md) is done, the endpoint is `InService` with the first version.

## Problem

The data of 2023 arrives, a new model is needed. But a model that passed the test set can still be wrong for the users of today. The way back must be fast and must not wait for a person.

## Solution

A deployment keeps the version before it for a trial of 15 minutes:

1. SageMaker starts a second instance with the new version and moves all traffic to it.
2. For 15 minutes it watches the alarm `e2e-mlops-hit-rate`: at least 3,000 purchases in 5 minutes, fewer than 15% of them among the 10 recommended books.
3. Alarm: the traffic moves back to the first instance. No alarm: the first instance is deleted.

The same alarm starts the retraining of [scenario 3](../3_data_drift/README.md). During a trial the endpoint is `Updating`, and the retrain function then does nothing.

## Commands

Upload all the data and run the pipeline, about 30 minutes. An email arrives; approve the second version:

```bash
export AWS_PROFILE=aws-e2e-mlops
python scripts/prepare_dataset.py --upload
python pipeline/pipeline.py --start
aws sagemaker update-model-package --model-approval-status Approved --model-package-arn \
  "$(aws sagemaker list-model-packages --model-package-group-name e2e-mlops \
  --query 'ModelPackageSummaryList[0].ModelPackageArn' --output text)"
```

Wait a few minutes until this prints `Updating` and `Baking`: the trial has started.

```bash
aws sagemaker describe-endpoint --endpoint-name e2e-mlops --output text --query \
  '[EndpointStatus, PendingDeploymentSummary.ProductionVariants[0].VariantStatus[0].Status]'
```

Now the incident, at once: a script plays the users and reports two purchases per user, of which only 10% are among the recommended books. It takes about 2 minutes.

```bash
python scripts/simulate_traffic.py
```

About a minute later the alarm is `ALARM` and the endpoint goes back: `InService` with the configuration of the first version. `FailureReason` names the alarm.

```bash
aws cloudwatch describe-alarms --alarm-names e2e-mlops-hit-rate --query 'MetricAlarms[0].StateValue'
aws sagemaker describe-endpoint --endpoint-name e2e-mlops --output text \
  --query '[EndpointStatus, EndpointConfigName, FailureReason]'
```

The Model Registry still shows the second version as approved. Reject it:

```bash
aws sagemaker update-model-package --model-approval-status Rejected --model-package-arn \
  "$(aws sagemaker list-model-packages --model-package-group-name e2e-mlops \
  --query 'ModelPackageSummaryList[0].ModelPackageArn' --output text)"
```

## Screens to open

| Screen | Where |
|---|---|
| The endpoint: two instances, then the rollback | SageMaker AI console, Inference, Endpoints, `e2e-mlops` |
| The alarm: purchases and hit rate | CloudWatch console, Alarms, `e2e-mlops-hit-rate` |
| The retrain function did nothing | CloudWatch console, Log groups, `/aws/lambda/e2e-mlops-retrain` |
| The model versions | Studio, Models, Registered models, `e2e-mlops` |

## What remains

- To go back by hand, approve an earlier version again. After the trial this takes as long as a deployment.
- Approve a version only when the endpoint is `InService` and the alarm is `OK`: else the approval is lost or rolled back at once.
- A version that answers with errors needs a second rollback alarm, on `Invocation5XXErrors`.
- After the trial nobody watches the model: [scenario 3](../3_data_drift/README.md).
