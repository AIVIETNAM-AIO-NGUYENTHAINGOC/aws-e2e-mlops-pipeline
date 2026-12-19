# AWS End-to-End MLOps Pipeline

A book recommender on AWS: predict the next book a user will buy and return the top 10. The model is the SageMaker built-in Factorization Machines, trained on the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) Books dataset. The model lifecycle is one SageMaker Pipeline, the infrastructure is CloudFormation, releases go through GitHub Actions.

## The project

| | |
|---|---|
| **Data** | Amazon Reviews 2023 (McAuley Lab, UC San Diego), Books: ratings and item metadata |
| **Task** | Predict the next book a user will buy, return the top 10 |
| **Model inputs** | One-hot user, previous book and next book, the time of both interactions, the user's earlier books, and the categories, author and price range of both books (the TransFM layout with content features) |
| **Algorithm** | SageMaker built-in Factorization Machines |
| **Metrics** | HR@10 and NDCG@10 |

The official 5-core set is cut down to fit a demo: the interactions of 2022 and 2023, then only users and books with at least 10 of them (10-core).

| | Users | Books | Interactions |
|---|---:|---:|---:|
| Official 5-core (1996 to 2023) | 776,370 | 495,063 | 9,488,297 |
| 2022 and 2023, 10-core | 1,943 | 1,719 | 40,215 |
| 2022, 10-core (first scenario) | 961 | 788 | 18,468 |

| # | Stage | Services | What it does |
|---|---|---|---|
| 1 | Sources | Python script, S3 | Download, filter, upload Parquet to `raw/` |
| 2 | Validate | SageMaker Processing | Keep valid rows, drop duplicates |
| 3 | Features | SageMaker Processing | Build (user, previous book, next book) triples with 8 random negatives each, split each user into train, validation (second-to-last) and test (last), write sparse RecordIO-protobuf |
| 4 | Tuning | SageMaker Automatic Model Tuning | 9 training jobs, 3 at a time; the best has the highest F score on the validation set. Then one training with its hyperparameters on train and validation together |
| 5 | Evaluation | SageMaker Processing | Rank all books for every test user, compute HR@10 and NDCG@10 |
| 6 | Registry | Model Registry | Register the model if it reaches the minimums, pending manual approval. Else the run fails |
| 7 | Deployment | EventBridge, Lambda, real-time endpoint | An approved version goes to the endpoint `e2e-mlops`. The version before it stays for 15 minutes: if the hit rate alarm goes off, the traffic moves back |
| 8 | Monitoring | CloudWatch, EventBridge, Lambda | The endpoint logs every purchase and whether it was among the 10 recommended books. Too few hits: add the purchases to the data and run the pipeline again |
| 9 | Notification | EventBridge, Lambda, SNS | An email to the administrator when a run ends: the scores and how to approve the version, or why the run failed |

## Repository layout

```
scripts/prepare_dataset.py   download and filter the dataset, upload it to S3
scripts/simulate_traffic.py  play the users: ask the endpoint for books, report purchases it does not expect
pipeline/pipeline.py         create or update the pipeline; with --start, also start a run and wait
pipeline/validate.py         validation step
pipeline/features.py         features step
pipeline/train.py            stand-in for the training step in the tests (myFM)
pipeline/evaluate.py         evaluation step; also packs the endpoint's model
pipeline/inference.py        code of the endpoint: a user id in, the 10 best books out
infra/template.yaml          CloudFormation: everything below
tests/                       run the step scripts on a small made-up dataset, build the pipeline definition
demo/                        the four scenarios, one README each
.github/workflows/           CI (ruff, pytest) and Pipeline (run on SageMaker after CI)
```

The stack `e2e-mlops` creates:

| Resource | Purpose |
|---|---|
| Bucket `e2e-mlops-<account-id>-<region>` | All data and artifacts |
| Role `e2e-mlops-sagemaker-execution` | The role SageMaker jobs run as |
| SageMaker domain `e2e-mlops`, user `default` | Studio, to see pipelines and models |
| Model Registry group `e2e-mlops` | The model versions |
| Role `e2e-mlops-github-actions` | Assumed by GitHub Actions through OIDC, only from `main` of this repository |
| Rule and function `e2e-mlops-deploy` | Deploy an approved version to the endpoint |
| Log group, metric `TopTenHit`, alarm `e2e-mlops-hit-rate` | The hit rate of the endpoint |
| Rule and function `e2e-mlops-retrain` | Started by the alarm: add the purchases to the data, start the pipeline |
| Topic `e2e-mlops`, rule and function `e2e-mlops-notify` | The email to the administrator |

## Setup

You need an AWS account with an IAM user that can create IAM, S3 and CloudFormation resources, 6 GB of free disk, Python 3.11 or later, Git, the GitHub CLI and AWS CLI v2 with `aws login`. The commands are bash.

### 1. Clone and install

```bash
git clone https://github.com/AIVIETNAM-AIO-NGUYENTHAINGOC/aws-e2e-mlops-pipeline.git
cd aws-e2e-mlops-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The checks of CI need no AWS account. They show that the code runs, not that the model is good:

```bash
ruff check .
pytest
```

### 2. Sign in to AWS

```bash
aws login --profile aws-e2e-mlops --region ap-southeast-1
export AWS_PROFILE=aws-e2e-mlops
aws sts get-caller-identity
```

Run the `export` line in every new shell. The session lasts up to 12 hours.

### 3. Create the AWS resources

An account holds one GitHub OIDC provider. If this command prints one, add `CreateOIDCProvider=false` to the deployment below:

```bash
aws iam list-open-id-connect-providers --output text | grep token.actions.githubusercontent.com
```

Deploy the stack into the default VPC. `AdminEmail` gets the emails about the runs:

```bash
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SUBNETS=$(aws ec2 describe-subnets --filters Name=vpc-id,Values=$VPC --query 'Subnets[].SubnetId' --output text | tr '\t' ',')

aws cloudformation deploy --stack-name e2e-mlops --template-file infra/template.yaml \
  --capabilities CAPABILITY_NAMED_IAM --parameter-overrides VpcId=$VPC SubnetIds=$SUBNETS \
  AdminEmail=<your address>
```

AWS sends that address an email, "AWS Notification - Subscription Confirmation". Choose **Confirm subscription** in it: until then no email is sent. Then this prints an ARN, not `PendingConfirmation`:

```bash
aws sns list-subscriptions-by-topic --query 'Subscriptions[].SubscriptionArn' --output text --topic-arn \
  "$(aws cloudformation describe-stacks --stack-name e2e-mlops \
  --query "Stacks[0].Outputs[?OutputKey=='AdminTopicArn'].OutputValue" --output text)"
```

For a fork, put the OIDC subject of your repository in the `GitHubSubjectPrefix` default of `infra/template.yaml`:

```bash
gh api repos/<owner>/<repo>/actions/oidc/customization/sub --jq .sub_claim_prefix
```

### 4. Prepare the dataset

```bash
python scripts/prepare_dataset.py
```

It downloads the ratings (144 MB) and the item metadata (4.9 GB) into `data/download/` and writes `interactions.parquet` (40,215 rows) and `items.parquet` (1,719 rows) to `data/processed/`. A file that exists is not rebuilt.

## Scenarios

Do them in this order: each one starts where the one before it ended.

| # | Scenario | Shows |
|---|---|---|
| 1 | [Pipeline on AWS](demo/1_pipeline/README.md) | The whole pipeline, started by hand, on the data of 2022. Approval, endpoint |
| 2 | [New data, new version, rollback](demo/2_new_version_rollback/README.md) | The data of 2023 gives a second version. An incident, and the endpoint goes back to the first version on its own |
| 3 | [Data drift](demo/3_data_drift/README.md) | The users change, the alarm goes off, the pipeline trains again |
| 4 | [CI/CD](demo/4_cicd/README.md) | A change of the code is pushed, GitHub Actions starts the run |

## Clean up: delete everything

```bash
export AWS_PROFILE=aws-e2e-mlops
BUCKET=e2e-mlops-$(aws sts get-caller-identity --query Account --output text)-$(aws configure get region)

# 1. Empty the data bucket: it is versioned, and CloudFormation deletes only empty buckets.
python -c "import boto3; boto3.resource('s3').Bucket('$BUCKET').object_versions.delete()"

# 2. Delete what the runs created: the endpoint (if there is one) with its models, and the model versions.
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

# 3. Delete the pipeline (created by pipeline/pipeline.py, not by the stack) and the stack.
aws sagemaker delete-pipeline --pipeline-name e2e-mlops
aws cloudformation delete-stack --stack-name e2e-mlops
aws cloudformation wait stack-delete-complete --stack-name e2e-mlops
```

What stays:

- The logs of the jobs and of the Lambda functions, in CloudWatch Logs.
- Maybe the EFS file system of the SageMaker domain: look for the tag `ManagedByAmazonSageMakerResource` in the EFS console.
- On GitHub: `gh variable delete AWS_ROLE_ARN --repo <owner>/<repo>` and `gh workflow disable pipeline.yml`.
- On your machine: `rm -rf data/download` (5 GB).

The stack deletes the GitHub OIDC provider if it created it. Other projects of the account that use it lose access.
