# AWS End-to-End MLOps Pipeline

A personalized book recommender on AWS: predict the next book a user will buy and return a top-10 list, trained with the SageMaker built-in Factorization Machines algorithm on the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) Books dataset. The whole model lifecycle runs as one SageMaker Pipeline, the infrastructure is CloudFormation, and releases go through GitHub Actions.

## Architecture

- **Sources:** one script downloads the dataset, filters it and uploads Parquet to S3.
- **SageMaker Pipelines** runs validation, feature engineering, training, evaluation and model registration as one workflow. A model that does not beat the baseline is not registered.
- **Deployment** starts from a manually approved model version: a real-time endpoint and Batch Transform.
- **CI/CD** uses GitHub Actions. It signs in to AWS with OIDC and updates the pipeline.

Not built yet: EventBridge triggers, monitoring and drift-triggered retraining. The pipeline is started by hand or by GitHub Actions. A diagram will be added when the build is complete.

## The project

| | |
|---|---|
| **Data** | Amazon Reviews 2023 (McAuley Lab, UC San Diego), Books: user reviews and item metadata |
| **Task** | Predict the next book a user will buy, return the top 10 |
| **Model inputs** | One-hot user, previous book and next book, the time of both interactions, the user's earlier books, and the categories, author and price range of both books. The layout follows TransFM with content features (see References) |
| **Algorithm** | SageMaker built-in Factorization Machines |
| **Metrics** | HR@10 and NDCG@10, compared with a "most popular books" baseline |

### Dataset

The official 5-core set keeps users and books with at least 5 interactions. To fit a demo, this project keeps the most recent 2 years and then keeps only users and books with at least 10 interactions in that window (10-core).

| | Users | Books | Interactions |
|---|---:|---:|---:|
| Official 5-core (1996 to 2023) | 776,370 | 495,063 | 9,488,297 |
| Last 2 years | 186,213 | 140,126 | 711,615 |
| Last 2 years, 10-core | 3,442 | 3,064 | 70,207 |

The last row is what the pipeline uses: three Parquet files, 26 MB in total.

### Pipeline stages

| # | Stage | Services | What it does | Status |
|---|---|---|---|---|
| 1 | Sources | Python script, S3 | Download, filter, upload Parquet to `raw/` | Built |
| 2 | Validate | SageMaker Processing | Keep rows with a valid user, book, rating and timestamp, drop duplicates, write clean Parquet to `processed/` | Built |
| 3 | Features | SageMaker Processing | Build (user, previous book, next book) triples, one-hot encode each part and add the time of both interactions, the user's earlier books and the categories, author and price range of both books, split each user's history into train, validation (second-to-last) and test (last), sample 8 random books per triple as negatives (popular books more often), write sparse RecordIO-protobuf to `features/` | Built |
| 4 | Tuning | SageMaker Automatic Model Tuning | Train the built-in Factorization Machines 10 times as a binary classifier, each on one `ml.m5.large` with other hyperparameters, and take the hyperparameters with the lowest log loss on the validation set. Then train once more with them on train and validation together: that is the model, in `model/` | Built |
| 5 | Evaluation | SageMaker Processing | Rank all books for every test user, compute HR@10 and NDCG@10, compare with the popularity baseline, write `evaluation/evaluation.json` | Built |
| 6 | Registry | Model Registry | If the model reaches the minimum HR@10 and NDCG@10, register it as a new version of the model group `e2e-mlops`, pending manual approval | Built |
| 7 | Deployment | EventBridge, Lambda, SageMaker real-time endpoint | When a person approves a model version in the Model Registry, a Lambda function puts it on the endpoint `e2e-mlops` (one `ml.t2.medium`): a user id in, the 10 best books out | Built, not yet run |
| 8 | Monitoring | Model Monitor, CloudWatch | Detect drift, trigger retraining | Later |

## Repository layout

```
scripts/prepare_dataset.py   download the dataset, keep 2 years, apply 10-core, write Parquet, upload to S3
pipeline/pipeline.py         create or update the SageMaker pipeline; with --start, also start a run
pipeline/inference.py        code of the endpoint: a user id in, the 10 best books out
pipeline/validate.py         validation step, runs inside a SageMaker Processing job
pipeline/features.py         features step, runs inside a SageMaker Processing job
pipeline/train.py            stand-in for the training step: a myFM Factorization Machine, for the tests
pipeline/evaluate.py         evaluation step, runs inside a SageMaker Processing job; also packs the endpoint's model
infra/template.yaml          CloudFormation: data bucket, roles, Model Registry group, deploy rule and function
requirements.txt             pinned dependencies
tests/                       run the step scripts on a small made-up dataset, build the pipeline definition
.github/workflows/ci.yml     CI: ruff and pytest on every push to main and every pull request
.github/workflows/pipeline.yml   on a push to main that changes pipeline/: update the pipeline and start a run
```

One CloudFormation stack, `e2e-mlops`, creates:

| Resource | Purpose |
|---|---|
| Bucket `e2e-mlops-<account-id>-<region>` | All data and artifacts. Versioned, private, encrypted |
| Role `e2e-mlops-sagemaker-execution` | The role SageMaker jobs run as |
| SageMaker domain `e2e-mlops`, user `default` | SageMaker Studio, for viewing pipelines and models in the browser |
| Model Registry group `e2e-mlops` | Holds every model version the pipeline registers |
| Role `e2e-mlops-github-actions` | The role GitHub Actions assumes through OIDC, trusted only for `main` of this repository. It can update and start the pipeline, nothing else |
| EventBridge rule and Lambda function `e2e-mlops-deploy`, role `e2e-mlops-deploy` | Deploy a model version to the endpoint `e2e-mlops` when it is approved in the Model Registry |

## Setup

**Prerequisites:** an AWS account with an IAM user (not root) that can sign in to the console and create IAM, S3 and CloudFormation resources, and about 12 GB of free disk space for the dataset download.

### 0. Install the tools

| Tool | Used for |
|---|---|
| Python 3.11 or later | The dataset script |
| AWS CLI v2, with the `aws login` command | Creating and deleting the AWS resources |
| Git | Cloning the repository |

macOS, with Homebrew:

```bash
brew install python awscli git
```

Linux: install Python and Git with your package manager, and the AWS CLI with the official installer:

```bash
curl -s "https://awscli.amazonaws.com/awscli-exe-linux-$(uname -m).zip" -o awscliv2.zip
unzip -q awscliv2.zip && sudo ./aws/install   # add --update to upgrade an existing install
```

Windows: the commands in this README are bash, so use WSL 2 and follow the Linux steps inside it.

Check the tools:

```bash
python3 --version
aws --version
aws login help > /dev/null && echo "aws login: available"   # if not, upgrade the AWS CLI
```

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
| `tests/test_steps.py` | The step scripts run from start to finish on a small made-up dataset: invalid rows are removed, each user is split into train, validation and test, the RecordIO files hold the same vectors as the `.npz` files, and the evaluation report is complete. Training uses `pipeline/train.py`, because the built-in algorithm runs only on SageMaker |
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

The script downloads three files into `data/download/` over parallel connections:

| File | Size |
|---|---:|
| Official 5-core ratings | 144 MB |
| Raw reviews | 6.2 GB |
| Item metadata | 4.9 GB |

It then keeps the last 2 years, applies 10-core, and writes the result to `data/processed/`:

| File | Rows | Size | Content |
|---|---:|---:|---|
| `interactions.parquet` | 70,207 | 0.8 MB | `user_id`, `parent_asin`, `rating`, `timestamp` |
| `reviews.parquet` | 70,207 | 25 MB | Review title and text, helpful votes, verified-purchase flag |
| `items.parquet` | 3,064 | 0.3 MB | Title, categories, price, store, ratings, details |

A file that already exists is not rebuilt, so delete `data/processed/` to start over. `--years` and `--k` change the window and the core size.

Upload the result to `raw/` in the data bucket:

```bash
python scripts/prepare_dataset.py --upload
```

### 5. Run the pipeline

```bash
python pipeline/pipeline.py --start
```

The script creates the SageMaker pipeline `e2e-mlops` (or updates it) and, with `--start`, starts a run. It has seven steps so far. The processing steps run on one `ml.t3.medium` instance, the training jobs of the tuning step on one `ml.m5.large` each, 5 at a time:

| Step | Reads | Writes |
|---|---|---|
| `Validate` | `raw/` | `processed/`: the three tables, valid rows only |
| `Features` | `processed/` | `features/`: `train/`, `validation/` and `full/` (both together) in RecordIO-protobuf, the same vectors as `.npz` and the triples as Parquet, the user and book index tables, the held-out test interactions with their vectors (`test.npz`, `candidates.npz`), and `meta.json` with the vector size |
| `Tune` | `features/train/`, `features/validation/` | `model/<job name>/output/model.tar.gz` for each of the 10 training jobs |
| `Train` | `features/full/`, the hyperparameters of the best job of `Tune` | `model/<job name>/output/model.tar.gz`: the model |
| `Evaluate` | `features/`, `model/` | `evaluation/`: `evaluation.json` with HR@10 and NDCG@10 of the model and of the popularity baseline, and `model.tar.gz` for the endpoint |
| `Evaluation` | `evaluation.json` | Nothing. The run goes on only if the model reaches HR@10 of 0.03 and NDCG@10 of 0.015 on the test set |
| `Register` | `model.tar.gz` packed by `Evaluate`: the scoring matrices and `inference.py` | A new version in the Model Registry group `e2e-mlops`, with status `PendingManualApproval` |

GitHub Actions does the same: the workflow `Pipeline` updates the pipeline and starts a run on every push to `main` that changes `pipeline/`, and when it is started by hand (Actions, Pipeline, Run workflow). It signs in to AWS with OIDC as the role `e2e-mlops-github-actions`, so GitHub stores no AWS secrets. It only needs to know which role to assume. Save the role ARN as a repository variable:

```bash
gh variable set AWS_ROLE_ARN --repo <owner>/<repo> --body "$(aws cloudformation describe-stacks \
  --stack-name e2e-mlops --query "Stacks[0].Outputs[?OutputKey=='GitHubActionsRoleArn'].OutputValue" --output text)"
```

Follow the run in SageMaker Studio: in the SageMaker AI console open Domains, `e2e-mlops`, User profiles, launch Studio for `default`, then choose Pipelines. Or from the CLI:

```bash
aws sagemaker list-pipeline-executions --pipeline-name e2e-mlops \
  --query 'PipelineExecutionSummaries[0].[PipelineExecutionStatus,StartTime]' --output text
```

New accounts often have a quota of 0 for larger Processing instances. If the step fails with a service limit error, request an increase in Service Quotas or change `instance_type` in `pipeline/pipeline.py`.

The later stages (registry onward) are not built yet. Their setup steps will be added here as they land.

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

The endpoint is one `ml.t2.medium` that runs, and costs, until it is deleted. To go back to an earlier version, set it to `Rejected` and then to `Approved` again.

## Clean up: delete everything

CloudFormation won't delete an S3 bucket that still has objects, so empty the bucket first:

```bash
export AWS_PROFILE=aws-e2e-mlops
BUCKET=e2e-mlops-$(aws sts get-caller-identity --query Account --output text)-$(aws configure get region)

# 1. Empty the data bucket. It is versioned, so delete every object version and
#    delete marker (one call handles up to 1000). Skip this if nothing was uploaded.
aws s3api delete-objects --bucket "$BUCKET" --delete "$(aws s3api list-object-versions --bucket "$BUCKET" \
  --query '{Objects: [Versions, DeleteMarkers][].{Key: Key, VersionId: VersionId}}' --output json)"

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

Deleting the SageMaker domain can leave its EFS file system behind. Look for one tagged `ManagedByAmazonSageMakerResource` in the EFS console and delete it there.

The stack deletes the GitHub OIDC provider if it created it. If other projects in the account use that provider, they lose access too.

On GitHub, delete the variable: `gh variable delete AWS_ROLE_ARN --repo <owner>/<repo>`. Without the stack, the `Pipeline` workflow fails on the next push to `main` that changes `pipeline/`.

On your machine, `data/download/` holds 11 GB that is only needed to rebuild the dataset with other settings: `rm -rf data/download`.

## References

Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego.

Pasricha and McAuley, *Translation-based Factorization Machines for Sequential Recommendation*, RecSys 2018. [PDF](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18a.pdf). The input vector (user, previous book, next book, time, content features), one sampled negative per interaction, and ratings treated as positive feedback follow this paper.

Pan, Liang and Xiong, *Two-Sided State-Space Models for Sequential Recommendation with Non-Random Multimodal Review Feedback*, 2026. [arXiv:2609.00165](https://arxiv.org/abs/2609.00165). The validity checks and the leave-last-two-out split follow this paper.
