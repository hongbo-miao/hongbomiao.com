import main
import pytest
from workflow_deploy.config import (
    DEVELOPMENT_DEPLOYMENT,
    PRODUCTION_DEPLOYMENT,
    STAGING_DEPLOYMENT,
)


class TestMain:
    @pytest.mark.parametrize(
        "deployment",
        [DEVELOPMENT_DEPLOYMENT, STAGING_DEPLOYMENT, PRODUCTION_DEPLOYMENT],
    )
    def test_accepts_deployment_parameters(
        self,
        deployment: dict,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ingested_paths: list[str] = []
        monkeypatch.setattr(
            main,
            "ingest_parquet_to_iceberg",
            lambda *args: ingested_paths.append(args[2]),
        )

        flow = main.hm_ingest_parquet_to_iceberg
        flow.fn(**flow.validate_parameters(deployment["parameters"]))

        assert ingested_paths == [deployment["parameters"]["config"]["source_path"]]
