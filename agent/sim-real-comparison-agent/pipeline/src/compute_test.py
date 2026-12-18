from compute import JobRunner, parallel_map, ray_job_manifest


class TestParallelMap:
    def test_outside_a_ray_job_it_is_a_plain_map(self) -> None:
        assert parallel_map(lambda value: value * 2, [1, 2, 3]) == [2, 4, 6]


class TestRayJobManifest:
    def test_cluster_is_deleted_when_the_job_ends(self) -> None:
        manifest = ray_job_manifest("ray", workers=3)
        assert manifest["spec"]["shutdownAfterJobFinishes"] is True
        workers = manifest["spec"]["rayClusterSpec"]["workerGroupSpecs"][0]
        assert workers["replicas"] == 3
        head = manifest["spec"]["rayClusterSpec"]["headGroupSpec"]["template"]["spec"]
        container = head["containers"][0]
        # The job modules import from src
        assert {"name": "PYTHONPATH", "value": container["workingDir"]} in container[
            "env"
        ]

    def test_default_backend_runs_locally(self) -> None:
        assert JobRunner().backend == "subprocess"
