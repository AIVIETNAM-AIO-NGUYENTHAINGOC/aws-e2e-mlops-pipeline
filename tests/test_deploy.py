"""Run the deploy function of infra/template.yaml against a fake AWS."""

import runpy

import botocore.client
import yaml
from botocore.exceptions import ClientError

PACKAGE = "arn:aws:sagemaker:ap-southeast-1:123456789012:model-package/e2e-mlops/3"
ROLE = "arn:aws:iam::123456789012:role/e2e-mlops-sagemaker-execution"


class Template(yaml.SafeLoader):
    """Reads a CloudFormation template: tags like !Sub and !GetAtt become plain values."""


Template.add_multi_constructor(
    "!", lambda loader, tag, node: getattr(loader, f"construct_{node.id}")(node)
)


def deploy(monkeypatch, tmp_path, number, serving=None, deployed=()):
    """Send the approval of a version to the function. `serving` is the endpoint's
    current config and `deployed` the versions that have a model and a config.
    Returns the calls that change something."""
    calls = []

    def fake_aws(client, operation, params):
        if operation.startswith(("Create", "Update")):
            calls.append((operation, params))
        elif operation == "DescribeEndpoint" and serving:
            return {"EndpointConfigName": serving}
        elif not set(params.values()) & set(deployed):
            raise ClientError({"Error": {"Code": "ValidationException"}}, operation)
        return params  # a description of what exists

    monkeypatch.setenv("EXECUTION_ROLE", ROLE)
    monkeypatch.setattr(botocore.client.BaseClient, "_make_api_call", fake_aws)
    with open("infra/template.yaml") as f:
        resources = yaml.load(f, Template)["Resources"]
    (tmp_path / "index.py").write_text(
        resources["DeployFunction"]["Properties"]["Code"]["ZipFile"]
    )
    function = runpy.run_path(tmp_path / "index.py")
    package = PACKAGE.replace("/3", f"/{number}")
    event = {"detail": {"ModelPackageVersion": number, "ModelPackageArn": package}}
    function["handler"](event, None)
    return calls


def test_first_approval_creates_the_endpoint(monkeypatch, tmp_path):
    model, config, endpoint = deploy(monkeypatch, tmp_path, 3)
    assert model == (
        "CreateModel",
        {
            "ModelName": "e2e-mlops-v3",
            "ExecutionRoleArn": ROLE,
            "Containers": [{"ModelPackageName": PACKAGE}],
        },
    )
    assert config[1]["ProductionVariants"][0]["ModelName"] == "e2e-mlops-v3"
    assert endpoint == (
        "CreateEndpoint",
        {"EndpointName": "e2e-mlops", "EndpointConfigName": "e2e-mlops-v3"},
    )


def test_new_version_updates_the_endpoint(monkeypatch, tmp_path):
    deployed = ["e2e-mlops-v2", "e2e-mlops-v30"]
    calls = deploy(monkeypatch, tmp_path, 3, "e2e-mlops-v2", deployed)
    assert [operation for operation, _ in calls] == [
        "CreateModel",
        "CreateEndpointConfig",
        "UpdateEndpoint",
    ]


def test_going_back_reuses_the_old_model(monkeypatch, tmp_path):
    deployed = ["e2e-mlops-v2", "e2e-mlops-v3"]
    calls = deploy(monkeypatch, tmp_path, 2, "e2e-mlops-v3", deployed)
    assert calls == [
        (
            "UpdateEndpoint",
            {"EndpointName": "e2e-mlops", "EndpointConfigName": "e2e-mlops-v2"},
        )
    ]


def test_version_already_deployed(monkeypatch, tmp_path):
    calls = deploy(monkeypatch, tmp_path, 3, "e2e-mlops-v3", ["e2e-mlops-v3"])
    assert calls == []
