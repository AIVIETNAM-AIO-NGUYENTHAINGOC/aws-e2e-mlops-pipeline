"""Create or update the SageMaker pipeline, then start one run.

export AWS_PROFILE=aws-e2e-mlops
python pipeline/pipeline.py
"""

import boto3
from sagemaker.core import image_uris
from sagemaker.core.processing import ScriptProcessor
from sagemaker.core.shapes import (
    ProcessingInput,
    ProcessingOutput,
    ProcessingS3Input,
    ProcessingS3Output,
)
from sagemaker.core.workflow.pipeline_context import PipelineSession
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import ProcessingStep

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
preprocess = ProcessingStep(
    name="Preprocess",
    step_args=processor.run(
        code="pipeline/preprocess.py",
        inputs=[
            ProcessingInput(
                input_name="raw",
                s3_input=ProcessingS3Input(
                    s3_uri=f"s3://{bucket}/raw",
                    s3_data_type="S3Prefix",
                    s3_input_mode="File",
                    local_path="/opt/ml/processing/input",
                ),
            )
        ],
        outputs=[
            ProcessingOutput(
                output_name="processed",
                s3_output=ProcessingS3Output(
                    s3_uri=f"s3://{bucket}/processed",
                    s3_upload_mode="EndOfJob",
                    local_path="/opt/ml/processing/output",
                ),
            )
        ],
    ),
)

pipeline = Pipeline(name="e2e-mlops", steps=[preprocess], sagemaker_session=session)
pipeline.upsert(role_arn=role)
execution = pipeline.start()
print(f"Started {execution.arn}")
