"""Run the deploy function of infra/template.yaml against a fake AWS."""

import runpy

import botocore.client
import yaml

PACKAGE = "arn:aws:sagemaker:ap-southeast-1:123456789012:model-package/e2e-mlops/3"
ROLE = "arn:aws:iam::123456789012:role/e2e-mlops-sagemaker-execution"


class Template(yaml.SafeLoader):
    """Reads a CloudFormation template: tags like !Sub and !GetAtt become plain values."""


Template.add_multi_constructor(
    "!", lambda loader, tag, node: getattr(loader, f"construct_{node.id}")(node)
)


def deploy(monkeypatch, tmp_path, number, serving=None, configs=()):
    """Send the approval of a version to the function. `serving` is the endpoint's
    current config and `configs` the ones that exist. Returns the calls that change something."""
    calls = []

    def fake_aws(client, operation, params):
        if operation.startswith(("Create", "Update")):
            calls.append((operation, params))
        return {
            "ListEndpoints": {
                "Endpoints": [{"EndpointName": "e2e-mlops"}] if serving else []
            },
            "DescribeEndpoint": {"EndpointConfigName": serving},
            "ListEndpointConfigs": {
                "EndpointConfigs": [{"EndpointConfigName": name} for name in configs]
            },
        }.get(operation, {})

    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-southeast-1")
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
    calls = deploy(
        monkeypatch, tmp_path, 3, serving="e2e-mlops-v2", configs=["e2e-mlops-v2"]
    )
    assert [operation for operation, _ in calls] == [
        "CreateModel",
        "CreateEndpointConfig",
        "UpdateEndpoint",
    ]


def test_going_back_reuses_the_old_model(monkeypatch, tmp_path):
    configs = ["e2e-mlops-v2", "e2e-mlops-v3", "e2e-mlops-v30"]
    calls = deploy(monkeypatch, tmp_path, 2, serving="e2e-mlops-v3", configs=configs)
    assert calls == [
        (
            "UpdateEndpoint",
            {"EndpointName": "e2e-mlops", "EndpointConfigName": "e2e-mlops-v2"},
        )
    ]


def test_version_already_deployed(monkeypatch, tmp_path):
    assert (
        deploy(
            monkeypatch, tmp_path, 3, serving="e2e-mlops-v3", configs=["e2e-mlops-v3"]
        )
        == []
    )
