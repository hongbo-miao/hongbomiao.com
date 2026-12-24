from pathlib import Path

import pytest
import yaml
from pcluster.schemas.cluster_schema import ClusterSchema


class TestSmoke:
    def test_config_matches_schema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
        config = yaml.safe_load(Path("config/hm-hpc-cluster-config.yaml").read_text())

        cluster = ClusterSchema(cluster_name="hm-hpc-cluster").load(config)

        assert [queue.name for queue in cluster.scheduling.queues] == [
            "spot-queue",
            "on-demand-queue",
        ]
