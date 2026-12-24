from unittest.mock import MagicMock, create_autospec

import boto3
import deploy
import pytest


class TestDeploy:
    def test_creates_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client = MagicMock()
        client.describe_endpoint.side_effect = [
            {"EndpointStatus": "Creating"},
            {"EndpointStatus": "InService"},
        ]
        monkeypatch.setattr(boto3, "client", lambda *_, **__: client)
        monkeypatch.setattr(
            boto3,
            "Session",
            lambda: MagicMock(region_name="us-west-2"),
        )
        monkeypatch.setattr(deploy, "Session", create_autospec(deploy.Session))
        monkeypatch.setattr(deploy.time, "sleep", lambda _: None)

        deploy.deploy()

        container = client.create_model.call_args.kwargs["PrimaryContainer"]
        assert container["Image"].startswith("301217895009.dkr.ecr.us-west-2.")
        endpoint_config = client.create_endpoint_config.call_args.kwargs
        assert (
            endpoint_config["ProductionVariants"][0]["ModelName"] == "resnet-50-model"
        )
        assert client.create_endpoint.call_args.kwargs == {
            "EndpointName": "resnet-50-endpoint",
            "EndpointConfigName": "resnet-50-endpoint-config",
        }
        assert client.describe_endpoint.call_count == 2
