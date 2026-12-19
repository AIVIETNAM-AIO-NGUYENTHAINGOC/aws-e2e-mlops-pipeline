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
    if operation == "ListObjectsV2":
        return {"Contents": [{"ETag": '"1a"'}, {"ETag": '"2b"'}]}
    return defaultdict(list)  # uploads of the step scripts, bucket checks


@pytest.fixture(scope="module")
def definition():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(botocore.client.BaseClient, "_make_api_call", fake_aws)
        pipeline = runpy.run_path("pipeline/pipeline.py")["pipeline"]
        return json.loads(pipeline.definition())


@pytest.fixture(scope="module")
def steps(definition):
    return definition["Steps"]


def test_steps_in_order(steps):
    names = [step["Name"] for step in steps]
    assert names == ["Validate", "Features", "Tune", "Train", "Evaluate", "QualityGate"]


FEATURES = {
    "Get": "Steps.Features.ProcessingOutputConfig.Outputs['output'].S3Output.S3Uri"
}


def written(folder):
    """A folder of what the features step of this run, or of an earlier one, wrote."""
    return {"Std:Join": {"On": "/", "Values": [FEATURES, folder, ""]}}


def test_every_step_reads_what_the_step_before_it_wrote(steps):
    """Not a fixed S3 location: the cache would then skip a step whose data changed."""
    processed = steps[1]["Arguments"]["ProcessingInputs"][0]["S3Input"]["S3Uri"]
    validated = "Steps.Validate.ProcessingOutputConfig.Outputs['output'].S3Output.S3Uri"
    assert processed == {"Get": validated}
    for step in steps[:2]:
        (out,) = step["Arguments"]["ProcessingOutputConfig"]["Outputs"]
        assert {"Get": "Execution.PipelineExecutionId"} in out["S3Output"]["S3Uri"][
            "Std:Join"
        ]["Values"]
    sources = [s["S3Input"]["S3Uri"] for s in steps[4]["Arguments"]["ProcessingInputs"]]
    assert FEATURES in sources


def test_new_raw_data_makes_the_first_step_a_new_job(definition, steps):
    (data,) = definition["Parameters"]
    assert (data["Name"], data["DefaultValue"]) == ("Data", "1a-2b")
    arguments = steps[0]["Arguments"]["AppSpecification"]["ContainerArguments"]
    assert arguments == [{"Get": "Parameters.Data"}]
    assert "ContainerArguments" not in steps[1]["Arguments"]["AppSpecification"]


def test_tuning_reads_the_training_channels(steps):
    job = steps[2]["Arguments"]["TrainingJobDefinition"]
    channels = {
        channel["ChannelName"]: channel["DataSource"]["S3DataSource"]["S3Uri"]
        for channel in job["InputDataConfig"]
    }
    assert channels == {"train": written("train"), "test": written("validation")}
    objective = steps[2]["Arguments"]["HyperParameterTuningJobConfig"]
    assert objective["HyperParameterTuningJobObjective"] == {
        "Type": "Maximize",
        "MetricName": "test:binary_f_beta",
    }


def test_final_model_trains_on_all_data_with_the_best_values(steps):
    job = steps[3]["Arguments"]
    (channel,) = job["InputDataConfig"]
    assert channel["DataSource"]["S3DataSource"]["S3Uri"] == written("full")
    best = "Steps.Tune.BestTrainingJob.TunedHyperParameters"
    assert job["HyperParameters"]["epochs"] == {"Get": f"{best}['epochs']"}
    assert job["HyperParameters"]["factors_lr"] == {"Get": f"{best}['factors_lr']"}
    assert job["HyperParameters"]["num_factors"] == "64"
    sources = {
        source["InputName"]: source["S3Input"]["S3Uri"]
        for source in steps[4]["Arguments"]["ProcessingInputs"]
    }
    assert sources["model"] == {"Get": "Steps.Train.ModelArtifacts.S3ModelArtifacts"}
    assert len(sources) == 4  # SageMaker refuses two inputs with one name


def test_model_is_registered_only_above_the_minimums(steps):
    gate = steps[5]["Arguments"]
    minimums = {"model.hr": 0.15, "model.ndcg": 0.08}
    for condition, (path, minimum) in zip(
        gate["Conditions"], minimums.items(), strict=True
    ):
        assert condition["Type"] == "GreaterThanOrEqualTo"
        assert condition["LeftValue"]["Std:JsonGet"]["Path"] == path
        assert condition["RightValue"] == minimum
    (below,) = gate["ElseSteps"]  # the run fails, so a run that succeeded has a model
    assert below["Type"] == "Fail"
    (register,) = gate["IfSteps"]
    assert register["Arguments"]["ModelPackageGroupName"] == "e2e-mlops"
    assert register["Arguments"]["ModelApprovalStatus"] == "PendingManualApproval"
    # The registered model is the one this run packed, not a file later runs overwrite.
    (container,) = register["Arguments"]["InferenceSpecification"]["Containers"]
    assert {"Get": "Execution.PipelineExecutionId"} in container["ModelDataUrl"][
        "Std:Join"
    ]["Values"]
    assert container["Environment"]["SAGEMAKER_PROGRAM"] == "inference.py"


def test_only_the_steps_before_evaluate_are_cached(steps):
    cached = [step["Name"] for step in steps if "CacheConfig" in step]
    assert cached == ["Validate", "Features", "Tune", "Train"]
