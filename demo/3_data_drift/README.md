# Scenario 3: data drift

Before: [scenario 2](../2_new_version_rollback/README.md) is done. The endpoint is `InService` with the first version, and the alarm `e2e-mlops-hit-rate` is `OK` again, 5 to 15 minutes after the script.

## Problem

A model is trained once, the users go on changing. Somebody must notice that the recommendations get worse, collect the new data and train again.

## Solution

The application reports every purchase to the endpoint, in a request with three more fields:

```json
{"user_id": "...", "purchased": "<parent_asin>", "rating": 5.0, "timestamp": 1694000000000}
```

| Resource | Does |
|---|---|
| Endpoint | Logs the purchase, with `"hit": 1` if the book was among the 10 it recommends to that user |
| Metric `TopTenHit` | One value per purchase: the average is the hit rate, the sample count the number of purchases |
| Alarm `e2e-mlops-hit-rate` | Goes off at 3,000 purchases in 5 minutes with a hit rate below 15% |
| Function `e2e-mlops-retrain` | Adds the logged purchases to `raw/interactions.parquet` and starts the pipeline |

## Commands

Check that the alarm is `OK`. Then the users change: the same script as in scenario 2, this time with no deployment in progress.

```bash
export AWS_PROFILE=aws-e2e-mlops
aws cloudwatch describe-alarms --alarm-names e2e-mlops-hit-rate --query 'MetricAlarms[0].StateValue'
python scripts/simulate_traffic.py
```

About a minute later the alarm is `ALARM`. The endpoint is `InService`, so this time a run starts:

```bash
aws cloudwatch describe-alarms --alarm-names e2e-mlops-hit-rate --query 'MetricAlarms[0].StateValue'
aws sagemaker list-pipeline-executions --pipeline-name e2e-mlops --max-results 1 \
  --query 'PipelineExecutionSummaries[0].[PipelineExecutionStatus,StartTime]' --output text
```

About 30 minutes later an email arrives: a third version waits for approval.

## Screens to open

| Screen | Where |
|---|---|
| One log line per purchase | CloudWatch console, Log groups, `/aws/sagemaker/Endpoints/e2e-mlops` |
| The alarm | CloudWatch console, Alarms, `e2e-mlops-hit-rate` |
| The run the function started | CloudWatch console, Log groups, `/aws/lambda/e2e-mlops-retrain` |
| The new version of the data | S3 console, the data bucket, `raw/interactions.parquet`, Versions |
| A run nobody started by hand | Studio, Pipelines, `e2e-mlops`, Executions |

## What remains

- The log also holds the purchases of scenario 2. The retraining adds every purchase of the log, each one once.
- The alarm starts the function only when it goes off. The next retraining needs it to be `OK` first.
- A change of the code still needs a person to start the run: [scenario 4](../4_cicd/README.md).
