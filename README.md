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
| **Model inputs** | User behavior profile, purchase history and last purchase, review signals, item popularity |
| **Algorithm** | SageMaker built-in Factorization Machines |
| **Metrics** | HR@10 and NDCG@10, compared with a "most popular books" baseline |

### Dataset

The official 5-core set keeps users and books with at least 5 interactions. To fit a demo, this project keeps the most recent 3 years and applies 5-core again to what is left.

| | Users | Books | Interactions |
|---|---:|---:|---:|
| Official 5-core (1996 to 2023) | 776,370 | 495,063 | 9,488,297 |
| Last 3 years | 272,675 | 195,935 | 1,259,831 |
| Last 3 years, 5-core applied again | 43,194 | 38,075 | 583,999 |

The last row is what the pipeline uses: three Parquet files, 174 MB in total.

### Pipeline stages

| # | Stage | Services | What it does | Status |
|---|---|---|---|---|
| 1 | Sources | Python script, S3 | Download, filter, upload Parquet to `raw/` | Built |
| 2 | Preprocess | SageMaker Processing | Drop incomplete rows, invalid ratings and duplicates, write clean Parquet to `processed/` | Built |
| 3 | Features | SageMaker Processing, Feature Store | Build user and item features, sample negatives, split by time, write sparse RecordIO-protobuf | Planned |
| 4 | Training | SageMaker Training | Train Factorization Machines as a binary classifier | Planned |
| 5 | Evaluation | SageMaker Processing | Compute HR@10 and NDCG@10, compare with the popularity baseline | Planned |
| 6 | Registry | Model Registry | Register the model version, pending manual approval | Planned |
| 7 | Deployment | SageMaker endpoint, Batch Transform | Serve the approved model | Planned |
| 8 | Monitoring | Model Monitor, CloudWatch | Detect drift, trigger retraining | Later |

## Repository layout

```
scripts/prepare_dataset.py   download the dataset, keep 3 years, apply 5-core, write Parquet, upload to S3
pipeline/pipeline.py         create or update the SageMaker pipeline and start a run
pipeline/preprocess.py       preprocessing step, runs inside a SageMaker Processing job
infra/template.yaml          CloudFormation: data bucket, SageMaker role, GitHub Actions role
requirements.txt             pinned dependencies
.github/workflows/ci.yml     CI: ruff on every push to main and every pull request
```

One CloudFormation stack, `e2e-mlops`, creates:

| Resource | Purpose |
|---|---|
| Bucket `e2e-mlops-<account-id>-<region>` | All data and artifacts. Versioned, private, encrypted |
| Role `e2e-mlops-sagemaker-execution` | The role SageMaker jobs run as |
| SageMaker domain `e2e-mlops`, user `default` | SageMaker Studio, for viewing pipelines and models in the browser |
| Role `e2e-mlops-github-actions` | The role GitHub Actions assumes through OIDC, trusted only for `main` of this repository. It has no permissions until the CD workflow is added |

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

It then keeps the last 3 years, applies 5-core again, and writes the result to `data/processed/`:

| File | Rows | Size | Content |
|---|---:|---:|---|
| `interactions.parquet` | 583,999 | 6 MB | `user_id`, `parent_asin`, `rating`, `timestamp` |
| `reviews.parquet` | 583,999 | 164 MB | Review title and text, helpful votes, verified-purchase flag |
| `items.parquet` | 38,075 | 3 MB | Title, categories, price, store, ratings, details |

A file that already exists is not rebuilt, so delete `data/processed/` to start over. `--years` changes the size of the window.

Upload the result to `raw/` in the data bucket:

```bash
python scripts/prepare_dataset.py --upload
```

### 5. Run the pipeline

```bash
python pipeline/pipeline.py
```

The script creates the SageMaker pipeline `e2e-mlops` (or updates it) and starts a run. The pipeline has one step so far, `Preprocess`, which reads `raw/`, cleans the three tables and writes them to `processed/`. It runs on one `ml.t3.medium` instance and takes about 3 minutes.

Follow the run in SageMaker Studio: in the SageMaker AI console open Domains, `e2e-mlops`, User profiles, launch Studio for `default`, then choose Pipelines. Or from the CLI:

```bash
aws sagemaker list-pipeline-executions --pipeline-name e2e-mlops \
  --query 'PipelineExecutionSummaries[0].[PipelineExecutionStatus,StartTime]' --output text
```

New accounts often have a quota of 0 for larger Processing instances. If the step fails with a service limit error, request an increase in Service Quotas or change `instance_type` in `pipeline/pipeline.py`.

The later stages (features onward) are not built yet. Their setup steps will be added here as they land.

## Clean up: delete everything

CloudFormation won't delete an S3 bucket that still has objects, so empty the bucket first:

```bash
export AWS_PROFILE=aws-e2e-mlops
BUCKET=e2e-mlops-$(aws sts get-caller-identity --query Account --output text)-$(aws configure get region)

# 1. Empty the data bucket. It is versioned, so delete every object version and
#    delete marker (one call handles up to 1000). Skip this if nothing was uploaded.
aws s3api delete-objects --bucket "$BUCKET" --delete "$(aws s3api list-object-versions --bucket "$BUCKET" \
  --query '{Objects: [Versions, DeleteMarkers][].{Key: Key, VersionId: VersionId}}' --output json)"

# 2. Delete the pipeline (it is created by pipeline/pipeline.py, not by the stack) and the stack.
aws sagemaker delete-pipeline --pipeline-name e2e-mlops
aws cloudformation delete-stack --stack-name e2e-mlops
aws cloudformation wait stack-delete-complete --stack-name e2e-mlops
```

Deleting the SageMaker domain can leave its EFS file system behind. Look for one tagged `ManagedByAmazonSageMakerResource` in the EFS console and delete it there.

The stack deletes the GitHub OIDC provider if it created it. If other projects in the account use that provider, they lose access too.

On your machine, `data/download/` holds 11 GB that is only needed to rebuild the dataset with other settings: `rm -rf data/download`.

## Data source

Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), McAuley Lab, UC San Diego.
