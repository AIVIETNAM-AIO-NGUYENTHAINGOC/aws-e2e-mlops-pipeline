"""Create or update the SageMaker pipeline. With --start, also start one run, wait for
it and print its result.

export AWS_PROFILE=aws-e2e-mlops
python pipeline/pipeline.py --start
"""

import json
import sys
import time

import boto3
from sagemaker.core import image_uris
from sagemaker.core.parameter import ContinuousParameter, IntegerParameter
from sagemaker.core.processing import ScriptProcessor
from sagemaker.core.shapes import (
    ProcessingInput,
    ProcessingOutput,
    ProcessingS3Input,
    ProcessingS3Output,
)
from sagemaker.core.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.core.workflow.execution_variables import ExecutionVariables
from sagemaker.core.workflow.functions import Join, JsonGet
from sagemaker.core.workflow.parameters import ParameterString
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.core.workflow.properties import PropertyFile
from sagemaker.mlops.workflow.condition_step import ConditionStep
from sagemaker.mlops.workflow.fail_step import FailStep
from sagemaker.mlops.workflow.model_step import ModelStep
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import (
    CacheConfig,
    ProcessingStep,
    TrainingStep,
    TuningStep,
)
from sagemaker.serve.model_builder import ModelBuilder
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import Compute, InputData, OutputDataConfig
from sagemaker.train.tuner import HyperparameterTuner

boto_session = boto3.Session()
region = boto_session.region_name
account = boto_session.client("sts").get_caller_identity()["Account"]
bucket = f"e2e-mlops-{account}-{region}"
role = f"arn:aws:iam::{account}:role/e2e-mlops-sagemaker-execution"
session = PipelineSession(boto_session=boto_session, default_bucket=bucket)

# The scikit-learn image from AWS already has pandas and pyarrow, so no image to build.
processor = ScriptProcessor(
    role=role,
    image_uri=image_uris.retrieve("sklearn", region, version="1.4-2"),
    command=["python3"],
    instance_type="ml.t3.medium",
    instance_count=1,
    sagemaker_session=session,
)

# A step whose job would be the same as in an earlier run (same script, settings and S3
# locations) is skipped and its earlier result is used. The content of an S3 location
# does not count, so every step writes to a folder of the run and the next step reads
# the folder of the step before it: when a step runs again, so do the steps after it.
cache = CacheConfig(enable_caching=True, expire_after="P30D")
# The first step reads raw/, where new files keep their names. Their ETags (a hash of
# the content) are passed to the step, which makes its job a new one when the data
# changes. The retrain function of infra/template.yaml starts a run with the ETags of
# that moment.
raw = boto_session.client("s3").list_objects_v2(Bucket=bucket, Prefix="raw/")
etags = "-".join(sorted(file["ETag"].strip('"') for file in raw["Contents"]))
data = ParameterString(name="Data", default_value=etags)


def run_folder(name):
    return Join(
        on="/",
        values=[f"s3://{bucket}/{name}", ExecutionVariables.PIPELINE_EXECUTION_ID],
    )


def output(step):
    """Where a processing step wrote; for a skipped step, the folder of the earlier run."""
    return step.properties.ProcessingOutputConfig.Outputs["output"].S3Output.S3Uri


def processing_step(name, code, sources, destination, arguments=None, **options):
    """A step that runs `code`. Each source (name: S3 location or local file) is put in
    /opt/ml/processing/input/<name>; /opt/ml/processing/output is uploaded to destination."""
    return ProcessingStep(
        name=name,
        step_args=processor.run(
            code=code,
            arguments=arguments,
            inputs=[
                ProcessingInput(
                    input_name=source,
                    s3_input=ProcessingS3Input(
                        s3_uri=location,
                        s3_data_type="S3Prefix",
                        s3_input_mode="File",
                        local_path=f"/opt/ml/processing/input/{source}",
                    ),
                )
                for source, location in sources.items()
            ],
            outputs=[
                ProcessingOutput(
                    output_name="output",
                    s3_output=ProcessingS3Output(
                        s3_uri=destination,
                        s3_upload_mode="EndOfJob",
                        local_path="/opt/ml/processing/output",
                    ),
                )
            ],
        ),
        **options,
    )


validate = processing_step(
    "Validate",
    "pipeline/validate.py",
    {"raw": f"s3://{bucket}/raw"},
    run_folder("processed"),
    arguments=[data],  # not read by the script
    cache_config=cache,
)

# Training needs the length of the input vector, which the features step writes to meta.json.
meta = PropertyFile(name="meta", output_name="output", path="meta.json")
features = processing_step(
    "Features",
    "pipeline/features.py",
    {"processed": output(validate)},
    run_folder("features"),
    property_files=[meta],
    cache_config=cache,
)

feature_dim = JsonGet(
    step_name=features.name, property_file=meta, json_path="feature_dim"
)


def trainer(**hyperparameters):
    """The built-in Factorization Machines algorithm, as a binary classifier."""
    return ModelTrainer(
        training_image=image_uris.retrieve("factorization-machines", region),
        role=role,
        compute=Compute(instance_type="ml.c5.xlarge", instance_count=1),
        hyperparameters={
            "feature_dim": Join(
                on="", values=[feature_dim]
            ),  # as text, like every hyperparameter
            "num_factors": 64,
            "predictor_type": "binary_classifier",
            "mini_batch_size": 1000,
            **hyperparameters,
        },
        output_data_config=OutputDataConfig(s3_output_path=f"s3://{bucket}/model"),
        sagemaker_session=session,
    )


def channel(name, folder):
    return InputData(
        channel_name=name,
        # The / at the end keeps out train.npz.
        data_source=Join(on="/", values=[output(features), folder, ""]),
        content_type="application/x-recordio-protobuf",
    )


# 9 training jobs, 3 at a time, each with other values from these ranges. The best one
# has the highest F score on the validation set. The cross entropy (log loss) is no
# guide here: after the users change, the models it prefers rank the books worse.
# Below 0.001 the latent vectors learn too little in 15 epochs.
ranges = {
    "epochs": IntegerParameter(5, 15),
    "factors_lr": ContinuousParameter(1e-3, 3e-3, "Logarithmic"),  # learning rates
    "linear_lr": ContinuousParameter(1e-4, 1e-2, "Logarithmic"),
    "factors_wd": ContinuousParameter(1e-6, 2e-5, "Logarithmic"),  # weight decay
    "linear_wd": ContinuousParameter(1e-6, 1e-3, "Logarithmic"),
}
tuner = HyperparameterTuner(
    model_trainer=trainer(),
    objective_metric_name="test:binary_f_beta",
    objective_type="Maximize",
    hyperparameter_ranges=ranges,
    max_jobs=9,
    max_parallel_jobs=3,
)
tune = TuningStep(
    name="Tune",
    step_args=tuner.tune(
        inputs=[channel("train", "train"), channel("test", "validation")]
    ),
    cache_config=cache,
)

# The final model: the best values, trained once more on train and validation together.
# The validation set holds each user's latest book before the test one.
best = tune.properties.BestTrainingJob.TunedHyperParameters
train = TrainingStep(
    name="Train",
    step_args=trainer(**{name: best[name] for name in ranges}).train(
        input_data_config=[channel("train", "full")]
    ),
    cache_config=cache,
)

# The step evaluates that model and packs the endpoint's model.tar.gz, in a folder of
# its own for every run of the pipeline: a registered model must not change when the
# pipeline runs again. That is also why this step is never skipped.
evaluation = run_folder("evaluation")
report = PropertyFile(name="report", output_name="output", path="evaluation.json")
evaluate = processing_step(
    "Evaluate",
    "pipeline/evaluate.py",
    {
        "features": output(features),
        "model": train.properties.ModelArtifacts.S3ModelArtifacts,
        "inference": "pipeline/inference.py",  # "code" is the name of the step script
    },
    evaluation,
    property_files=[report],
)

# A new version in the Model Registry, waiting for a person to approve it. The endpoint
# runs inference.py from the model.tar.gz in the scikit-learn image.
model = ModelBuilder(
    s3_model_data_url=Join(on="/", values=[*evaluation.values, "model.tar.gz"]),
    image_uri=processor.image_uri,
    env_vars={
        "SAGEMAKER_PROGRAM": "inference.py",
        "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
    },
    role_arn=role,
    sagemaker_session=session,
)
register = ModelStep(
    name="Register",
    step_args=model.register(
        model_package_group_name="e2e-mlops",
        content_types=["application/json"],
        response_types=["application/json"],
        inference_instances=["ml.t2.medium"],
        approval_status="PendingManualApproval",
    ),
)


# Quality gate: a model is registered only if it reaches both minimums on the test set.
# Else the run fails, so a run that succeeded always has a model version waiting for
# approval.
minimums = {"hr": 0.15, "ndcg": 0.08}
below = FailStep(
    name="BelowMinimums",
    error_message=f"The model is below the minimums {minimums}: not registered",
)
check = ConditionStep(
    name="QualityGate",
    conditions=[
        ConditionGreaterThanOrEqualTo(
            left=JsonGet(
                step_name=evaluate.name,
                property_file=report,
                json_path=f"model.{name}",
            ),
            right=minimum,
        )
        for name, minimum in minimums.items()
    ],
    if_steps=[register],
    else_steps=[below],
)

pipeline = Pipeline(
    name="e2e-mlops",
    parameters=[data],
    steps=[validate, features, tune, train, evaluate, check],
    sagemaker_session=session,
)


def follow(run):
    """Wait for the run to end and print its steps and scores. Exit 1 unless it
    succeeded: a run whose model is below the minimums fails."""
    sagemaker = boto_session.client("sagemaker")
    while True:
        status = sagemaker.describe_pipeline_execution(PipelineExecutionArn=run)
        status = status["PipelineExecutionStatus"]
        if status not in ["Executing", "Stopping"]:
            break
        time.sleep(60)
    steps = sagemaker.list_pipeline_execution_steps(PipelineExecutionArn=run)
    steps = steps["PipelineExecutionSteps"][::-1]  # listed newest first
    for step in steps:
        print(step["StepName"], step["StepStatus"], step.get("FailureReason", ""))
    if status != "Succeeded":
        sys.exit(f"The run ended as {status}")
    key = f"evaluation/{run.split('/')[-1]}/evaluation.json"
    scores = boto_session.client("s3").get_object(Bucket=bucket, Key=key)["Body"]
    scores = json.load(scores)["model"]
    print(f"HR@10 {scores['hr']:.4f}, NDCG@10 {scores['ndcg']:.4f}")
    print("A new model version is registered: approve it in the Model Registry")


if __name__ == "__main__":
    pipeline.upsert(role_arn=role)
    if "--start" in sys.argv:
        run = pipeline.start().arn
        print(f"Started {run}")
        follow(run)
