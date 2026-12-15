"""Build the pipeline definition without AWS and check its steps."""

import json
import runpy
from collections import defaultdict

import botocore.client
import pytest


def fake_aws(client, operation, params):
    """Answer the calls the SDK makes while it builds the definition."""
    if operation == "GetCallerIdentity":
        return {"Account": "123456789012"}
    if operation == "GetRole":
        return {"Role": {"Arn": f"arn:aws:iam::123456789012:role/{params['RoleName']}"}}
    return defaultdict(list)  # uploads of the step scripts, bucket checks


@pytest.fixture(scope="module")
def steps():
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("AWS_PROFILE", raising=False)
        patch.setenv("AWS_ACCESS_KEY_ID", "test")
        patch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        patch.setenv("AWS_DEFAULT_REGION", "ap-southeast-1")
        patch.setattr(botocore.client.BaseClient, "_make_api_call", fake_aws)
        pipeline = runpy.run_path("pipeline/pipeline.py")["pipeline"]
        return json.loads(pipeline.definition())["Steps"]


def test_steps_in_order(steps):
    names = [step["Name"] for step in steps]
    assert names == ["Validate", "Features", "Tune", "Train", "Evaluate", "Evaluation"]


def test_tuning_reads_the_training_channels(steps):
    job = steps[2]["Arguments"]["TrainingJobDefinition"]
    channels = {
        channel["ChannelName"]: channel["DataSource"]["S3DataSource"]["S3Uri"]
        for channel in job["InputDataConfig"]
    }
    bucket = "s3://e2e-mlops-123456789012-ap-southeast-1"
    assert channels == {
        "train": f"{bucket}/features/train/",
        "test": f"{bucket}/features/validation/",
    }


def test_final_model_trains_on_all_data_with_the_best_values(steps):
    job = steps[3]["Arguments"]
    (channel,) = job["InputDataConfig"]
    assert channel["DataSource"]["S3DataSource"]["S3Uri"].endswith("/features/full/")
    best = "Steps.Tune.BestTrainingJob.TunedHyperParameters"
    assert job["HyperParameters"]["epochs"] == {"Get": f"{best}['epochs']"}
    assert job["HyperParameters"]["factors_lr"] == {"Get": f"{best}['factors_lr']"}
    assert job["HyperParameters"]["num_factors"] == "64"
    model = steps[4]["Arguments"]["ProcessingInputs"]
    assert {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"} in [
        source["S3Input"]["S3Uri"] for source in model
    ]


def test_model_is_registered_only_above_the_minimums(steps):
    gate = steps[5]["Arguments"]
    minimums = {"model.hr": 0.03, "model.ndcg": 0.015}
    for condition, (path, minimum) in zip(
        gate["Conditions"], minimums.items(), strict=True
    ):
        assert condition["Type"] == "GreaterThanOrEqualTo"
        assert condition["LeftValue"]["Std:JsonGet"]["Path"] == path
        assert condition["RightValue"] == minimum
    (register,) = gate["IfSteps"]
    assert register["Arguments"]["ModelPackageGroupName"] == "e2e-mlops"
    assert register["Arguments"]["ModelApprovalStatus"] == "PendingManualApproval"
    # The registered model is the one this run packed, not a file later runs overwrite.
    (container,) = register["Arguments"]["InferenceSpecification"]["Containers"]
    assert {"Get": "Execution.PipelineExecutionId"} in container["ModelDataUrl"][
        "Std:Join"
    ]["Values"]
    assert container["Environment"]["SAGEMAKER_PROGRAM"] == "inference.py"
    assert gate["ElseSteps"] == []
