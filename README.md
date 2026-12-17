# AWS End-to-End MLOps Pipeline

A personalized book recommender on AWS: predict the next book a user will buy and return a top-10 list, trained with the SageMaker built-in Factorization Machines algorithm on the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) Books dataset. The whole model lifecycle runs as one SageMaker Pipeline, the infrastructure is CloudFormation, and releases go through GitHub Actions.

## Architecture

- **Sources:** one script downloads the dataset, filters it and uploads Parquet to S3.
- **SageMaker Pipelines** runs validation, feature engineering, training, evaluation and model registration as one workflow. A model below the minimum HR@10 and NDCG@10 is not registered.
- **Deployment** starts when a person approves a model version: EventBridge calls a Lambda function, which puts the version on a real-time endpoint.
- **CI/CD** uses GitHub Actions. After CI passes, it signs in to AWS with OIDC, updates the pipeline, starts a run and waits for its result.

## The project

| | |
|---|---|
| **Data** | Amazon Reviews 2023 (McAuley Lab, UC San Diego), Books: ratings and item metadata |
| **Task** | Predict the next book a user will buy, return the top 10 |
| **Model inputs** | One-hot user, previous book and next book, the time of both interactions, the user's earlier books, and the categories, author and price range of both books. The layout follows TransFM with content features (see References) |
| **Algorithm** | SageMaker built-in Factorization Machines |
| **Metrics** | HR@10 and NDCG@10, compared with a "most popular books" baseline |

### Dataset

The official 5-core set keeps users and books with at least 5 interactions. To fit a demo, this project keeps the interactions of 2022 and 2023 and then keeps only users and books with at least 10 interactions in those years (10-core).

| | Users | Books | Interactions |
|---|---:|---:|---:|
| Official 5-core (1996 to 2023) | 776,370 | 495,063 | 9,488,297 |
| 2022 and 2023 | 159,934 | 122,597 | 573,949 |
| 2022 and 2023, 10-core | 1,943 | 1,719 | 40,215 |

### Pipeline stages

| # | Stage | Services | What it does |
|---|---|---|---|
| 1 | Sources | Python script, S3 | Download, filter, upload Parquet to `raw/` |
| 2 | Validate | SageMaker Processing | Keep rows with a valid user, book, rating and timestamp, drop duplicates, write clean Parquet to `processed/` |
| 3 | Features | SageMaker Processing | Build (user, previous book, next book) triples, one-hot encode each part and add the time of both interactions, the user's earlier books and the categories, author and price range of both books, split each user's history into train, validation (second-to-last) and test (last), sample 8 random books per triple as negatives (popular books more often), write sparse RecordIO-protobuf to `features/` |
| 4 | Tuning | SageMaker Automatic Model Tuning | Train the built-in Factorization Machines 9 times, 3 at a time, as a binary classifier, each on one `ml.c5.xlarge` with other hyperparameters, and take the hyperparameters with the highest F score on the validation set. Then train once more with them on train and validation together: that is the model, in `model/` |
| 5 | Evaluation | SageMaker Processing | Rank all books for every test user, compute HR@10 and NDCG@10, compare with the popularity baseline, write `evaluation/<run id>/evaluation.json` |
| 6 | Registry | Model Registry | If the model reaches the minimum HR@10 and NDCG@10, register it as a new version of the model group `e2e-mlops`, pending manual approval |
| 7 | Deployment | EventBridge, Lambda, SageMaker real-time endpoint | When a person approves a model version in the Model Registry, a Lambda function puts it on the endpoint `e2e-mlops` (one `ml.t2.medium`): a user id in, the 10 best books out |
| 8 | Monitoring | CloudWatch Logs, metric and alarm, EventBridge, Lambda | The endpoint logs every purchase it is told about, and whether the book was among the 10 it recommended. When there are at least 3,000 purchases in 5 minutes and fewer than 15% of them are, a Lambda function adds the logged purchases to the raw data and starts the pipeline again |

## Repository layout

```
scripts/prepare_dataset.py   download the dataset, keep 2022 and 2023, apply 10-core, write Parquet, upload to S3
scripts/simulate_purchases.py   report purchases the model does not expect to the endpoint (drift)
pipeline/pipeline.py         create or update the SageMaker pipeline; with --start, also start a run and wait for its result
pipeline/inference.py        code of the endpoint: a user id in, the 10 best books out; logs reported purchases
pipeline/validate.py         validation step, runs inside a SageMaker Processing job
pipeline/features.py         features step, runs inside a SageMaker Processing job
pipeline/train.py            stand-in for the training step: a myFM Factorization Machine, for the tests
pipeline/evaluate.py         evaluation step, runs inside a SageMaker Processing job; also packs the endpoint's model
infra/template.yaml          CloudFormation: data bucket, roles, Studio domain, Model Registry group, deploy and retrain functions, hit rate alarm
requirements.txt             pinned dependencies
tests/                       run the step scripts on a small made-up dataset, build the pipeline definition
.github/workflows/ci.yml     CI: ruff and pytest on every push to main and every pull request
.github/workflows/pipeline.yml   after CI passes on main, if pipeline/ changed: update the pipeline, start a run, wait for its result
```

One CloudFormation stack, `e2e-mlops`, creates:

| Resource | Purpose |
|---|---|
| Bucket `e2e-mlops-<account-id>-<region>` | All data and artifacts. Versioned, private, encrypted |
| Role `e2e-mlops-sagemaker-execution` | The role SageMaker jobs run as |
| SageMaker domain `e2e-mlops`, user `default` | SageMaker Studio, for viewing pipelines and models in the browser |
| Model Registry group `e2e-mlops` | Holds every model version the pipeline registers |
| Role `e2e-mlops-github-actions` | The role GitHub Actions assumes through OIDC, trusted only for `main` of this repository. It can only upload the step scripts, update the pipeline, start a run and read its result |
| EventBridge rule and Lambda function `e2e-mlops-deploy`, role `e2e-mlops-deploy` | Deploy a model version to the endpoint `e2e-mlops` when it is approved in the Model Registry |

## Setup

**Prerequisites:** an AWS account with an IAM user (not root) that can sign in to the console and create IAM, S3 and CloudFormation resources, and about 6 GB of free disk space for the dataset download.

**Tools:** Python 3.11 or later, Git, the GitHub CLI (`gh`) and AWS CLI v2 recent enough to have `aws login` (check: `aws login help`). The commands are bash: on Windows use WSL 2.

### 1. Clone and install

```bash
git clone https://github.com/AIVIETNAM-AIO-NGUYENTHAINGOC/aws-e2e-mlops-pipeline.git
cd aws-e2e-mlops-pipeline

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the checks that CI runs. They need no AWS account:

```bash
ruff check .
pytest
```

| Test file | What it checks |
|---|---|
| `tests/test_steps.py` | The step scripts run from start to finish on a small made-up dataset: invalid rows are removed, each user is split into train, validation and test, the RecordIO files hold the same vectors as the `.npz` files, and the evaluation report is complete. Training uses `pipeline/train.py`, because the built-in algorithm runs only on SageMaker. The packed model answers like the endpoint: 10 new books for a known user, popular books for an unknown one |
| `tests/test_pipeline.py` | The pipeline definition builds without AWS, with the steps in order, the training channels in the right folders, the final training on all data with the best hyperparameters, and registration only when the model reaches the minimums |

These tests show that the code runs. They say nothing about the quality of the model: that is the job of the pipeline.

### 2. Sign in to AWS

Sign in to a profile named `aws-e2e-mlops`. `aws login` opens the browser for a console sign-in and gives the CLI temporary credentials that it refreshes on its own:

```bash
aws login --profile aws-e2e-mlops --region ap-southeast-1
export AWS_PROFILE=aws-e2e-mlops
aws sts get-caller-identity   # check the account and user you are signed in as
```

Every command below uses that profile, so run the `export` line again in each new shell. The session lasts up to 12 hours; when it expires, run `aws login --profile aws-e2e-mlops` again.

### 3. Create the AWS resources

An account can hold only one GitHub OIDC provider. Check whether yours already has one:

```bash
aws iam list-open-id-connect-providers --output text | grep token.actions.githubusercontent.com
```

Deploy the stack into the account's default VPC, which SageMaker Studio needs. If the command above printed a provider, add `CreateOIDCProvider=false` after the other parameters so the stack reuses it:

```bash
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values=$VPC --query 'Subnets[].SubnetId' --output text | tr '\t' ',')

aws cloudformation deploy --stack-name e2e-mlops --template-file infra/template.yaml \
  --capabilities CAPABILITY_NAMED_IAM --parameter-overrides VpcId=$VPC SubnetIds=$SUBNETS
```

Check the result:

```bash
aws cloudformation describe-stacks --stack-name e2e-mlops --query 'Stacks[0].Outputs' --output table
```

The template trusts this repository by default. For a fork, read the OIDC subject of your repository and put it in the `GitHubSubjectPrefix` default in `infra/template.yaml`:

```bash
gh api repos/<owner>/<repo>/actions/oidc/customization/sub --jq .sub_claim_prefix
```

### 4. Prepare the dataset

```bash
python scripts/prepare_dataset.py
```

The script downloads the official 5-core ratings (144 MB) and the item metadata (4.9 GB) into `data/download/` over parallel connections.

It then keeps 2022 and 2023, applies 10-core, and writes the result to `data/processed/`:

| File | Rows | Size | Content |
|---|---:|---:|---|
| `interactions.parquet` | 40,215 | 0.5 MB | `user_id`, `parent_asin`, `rating`, `timestamp` |
| `items.parquet` | 1,719 | 0.2 MB | Title, categories, price, store, ratings, details |

A file that already exists is not rebuilt, so delete `data/processed/` to start over. The years and the core size are `YEARS` and `K` at the top of the script.

Upload the result to `raw/` in the data bucket:

```bash
python scripts/prepare_dataset.py --upload
```

### 5. Run the pipeline

```bash
python pipeline/pipeline.py --start
```

The script creates the SageMaker pipeline `e2e-mlops` (or updates it) and, with `--start`, starts a run, waits for it (about 30 minutes) and prints the status of each step and the scores. It fails when the run fails or the model is below the minimums. Stop the script and the run goes on. It has seven steps (`Register` runs inside `Evaluation`). The processing steps run on one `ml.t3.medium` instance, the training jobs of the tuning step on one `ml.c5.xlarge` each, 3 at a time:

| Step | Reads | Writes |
|---|---|---|
| `Validate` | `raw/` | `processed/<run id>/`: the two tables, valid rows only |
| `Features` | `processed/<run id>/` | `features/<run id>/`: `train/`, `validation/` and `full/` (both together) in RecordIO-protobuf, the same vectors as `.npz` and the triples as Parquet, the user and book index tables, the held-out test interactions with their vectors (`test.npz`, `candidates.npz`), and `meta.json` with the vector size |
| `Tune` | `train/` and `validation/` of the features | `model/<job name>/output/model.tar.gz` for each of the 9 training jobs |
| `Train` | `full/` of the features, the hyperparameters of the best job of `Tune` | `model/<job name>/output/model.tar.gz`: the model |
| `Evaluate` | The features, the model of `Train` | `evaluation/<run id>/`: `evaluation.json` with HR@10 and NDCG@10 of the model and of the popularity baseline, and `model.tar.gz` for the endpoint |
| `Evaluation` | `evaluation.json` | Nothing. The run goes on only if the model reaches HR@10 of 0.15 and NDCG@10 of 0.08 on the test set |
| `Register` | `model.tar.gz` packed by `Evaluate`: the scoring matrices and `inference.py` | A new version in the Model Registry group `e2e-mlops`, with status `PendingManualApproval` |

The first four steps are cached for 30 days: a step whose script, settings and S3 locations are the same as in an earlier run is skipped, and its earlier result is used. Every step writes to a folder of the run and the next step reads that folder, so when a step runs again, the steps after it do too. New data in `raw/` counts as a change too, once `pipeline/pipeline.py` has run again: it passes the hashes of those files to the first step.

GitHub Actions does the same. The workflow `Pipeline` starts when the workflow `CI` has passed on a push to `main`: if `pipeline/` changed since its last successful run, it updates the pipeline, starts a run and waits. Its job is green only when the run on SageMaker succeeds and the model reaches the minimum HR@10 and NDCG@10, so a green job means a model version waits for approval; otherwise the job fails and GitHub sends its usual email. It also runs when started by hand (Actions, Pipeline, Run workflow). It signs in to AWS with OIDC as the role `e2e-mlops-github-actions`, so GitHub stores no AWS secrets. It only needs to know which role to assume. Save the role ARN as a repository variable:

```bash
gh variable set AWS_ROLE_ARN --repo <owner>/<repo> --body "$(aws cloudformation describe-stacks \
  --stack-name e2e-mlops --query "Stacks[0].Outputs[?OutputKey=='GitHubActionsRoleArn'].OutputValue" --output text)"
```

Follow the run in SageMaker Studio: in the SageMaker AI console open Domains, `e2e-mlops`, User profiles, launch Studio for `default`, then choose Pipelines. Or from the CLI:

```bash
aws sagemaker list-pipeline-executions --pipeline-name e2e-mlops \
  --query 'PipelineExecutionSummaries[0].[PipelineExecutionStatus,StartTime]' --output text
```

If `Tune` fails with a service limit error, request a higher quota for `ml.c5.xlarge for training job usage` in Service Quotas, or lower `max_parallel_jobs` in `pipeline/pipeline.py`.

A run reads and writes the same S3 folders as the one before it, so wait for a run to end before you start the next.

### 6. Approve a model and call the endpoint

A run whose model reaches the minimums registers a model version with the status `PendingManualApproval`. Approve it in Studio (Models, Registered models, `e2e-mlops`), or from the CLI:

```bash
aws sagemaker update-model-package --model-approval-status Approved --model-package-arn \
  "$(aws sagemaker list-model-packages --model-package-group-name e2e-mlops \
  --query 'ModelPackageSummaryList[0].ModelPackageArn' --output text)"
```

The approval starts the Lambda function `e2e-mlops-deploy`, which puts that version on the endpoint `e2e-mlops`. The first time, the endpoint takes a few minutes to start. Then ask it for the 10 best books of a user:

```bash
aws sagemaker-runtime invoke-endpoint --endpoint-name e2e-mlops --content-type application/json \
  --cli-binary-format raw-in-base64-out --body '{"user_id": "<a user_id of the dataset>"}' /dev/stdout
```

The endpoint is one `ml.t2.medium` that runs, and costs, until it is deleted. To go back to an earlier version, set it to `Rejected` and then to `Approved` again. Wait until the endpoint is `InService` before you approve another version: an approval that arrives while the endpoint is changing is lost.

### 7. Monitor the model and train it again

A recommendation is good when the user takes one of the 10 books. So the application tells the endpoint about every purchase, in a request like the one above with three more fields:

```json
{"user_id": "...", "purchased": "<parent_asin>", "rating": 5.0, "timestamp": 1694000000000}
```

The endpoint answers as before and writes one line to its log, with `"hit": 1` if the book was among the 10 it recommends to that user, else 0. From there on it is CloudWatch:

| Resource | What it does |
|---|---|
| Log group `/aws/sagemaker/Endpoints/e2e-mlops` | Holds the lines for 30 days |
| Metric `TopTenHit` in the namespace `e2e-mlops` | One value per purchase, 1 or 0: its average is the hit rate, its sample count the number of purchases |
| Alarm `e2e-mlops-hit-rate` | Goes off when 5 minutes have at least 3,000 purchases, enough new data to train on, and a hit rate below 15%, the minimum HR@10 a model needs to be registered |
| Lambda function `e2e-mlops-retrain` | Started by the alarm: adds every purchase in the log to `raw/interactions.parquet` and starts the pipeline, unless a run is in progress |

So the new model learns from the old data and the purchases. The bucket keeps the earlier versions of the file. It is registered like any other, and serves once a person approves it.

There is no application here, so a script plays the users. It asks the endpoint what it recommends to each user and reports two purchases per user, of which only 10% are among the recommended books, below the 15% of the alarm. The others are books that some user of the dataset took right after this user's latest book, so the model can learn them.

```bash
python scripts/simulate_purchases.py
```

A few minutes later the alarm goes off and a run of the pipeline starts:

```bash
aws cloudwatch describe-alarms --alarm-names e2e-mlops-hit-rate --query 'MetricAlarms[0].StateValue'
aws sagemaker list-pipeline-executions --pipeline-name e2e-mlops --max-results 1
```

## Clean up: delete everything

CloudFormation won't delete an S3 bucket that still has objects, so empty the bucket first:

```bash
export AWS_PROFILE=aws-e2e-mlops
BUCKET=e2e-mlops-$(aws sts get-caller-identity --query Account --output text)-$(aws configure get region)

# 1. Empty the data bucket. It is versioned, so delete every version of every object.
python -c "import boto3; boto3.resource('s3').Bucket('$BUCKET').object_versions.delete()"

# 2. Delete what the runs created: the endpoint with its models, and the model versions.
aws sagemaker delete-endpoint --endpoint-name e2e-mlops
for name in $(aws sagemaker list-endpoint-configs --name-contains e2e-mlops-v \
  --query 'EndpointConfigs[].EndpointConfigName' --output text); do
  aws sagemaker delete-endpoint-config --endpoint-config-name "$name"
  aws sagemaker delete-model --model-name "$name"
done
for arn in $(aws sagemaker list-model-packages --model-package-group-name e2e-mlops \
  --query 'ModelPackageSummaryList[].ModelPackageArn' --output text); do
  aws sagemaker delete-model-package --model-package-name "$arn"
done

# 3. Delete the pipeline (it is created by pipeline/pipeline.py, not by the stack) and the stack.
aws sagemaker delete-pipeline --pipeline-name e2e-mlops
aws cloudformation delete-stack --stack-name e2e-mlops
aws cloudformation wait stack-delete-complete --stack-name e2e-mlops
```

The logs of the jobs, the endpoint and the deploy function stay in CloudWatch Logs. Deleting the SageMaker domain can leave its EFS file system behind. Look for one tagged `ManagedByAmazonSageMakerResource` in the EFS console and delete it there.

The stack deletes the GitHub OIDC provider if it created it. If other projects in the account use that provider, they lose access too.

On GitHub, delete the variable: `gh variable delete AWS_ROLE_ARN --repo <owner>/<repo>`. Without the stack, the `Pipeline` workflow fails the next time `pipeline/` changes on `main`.

On your machine, `data/download/` holds 5 GB that is only needed to rebuild the dataset with other settings: `rm -rf data/download`.

## References

Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego.

Pasricha and McAuley, *Translation-based Factorization Machines for Sequential Recommendation*, RecSys 2018. [PDF](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18a.pdf). The input vector (user, previous book, next book, time, content features) and ratings treated as positive feedback follow this paper.

Pan, Liang and Xiong, *Two-Sided State-Space Models for Sequential Recommendation with Non-Random Multimodal Review Feedback*, 2026. [arXiv:2609.00165](https://arxiv.org/abs/2609.00165). The validity checks and the leave-last-two-out split follow this paper.
