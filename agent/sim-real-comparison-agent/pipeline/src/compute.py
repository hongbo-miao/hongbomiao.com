"""
Where heavy asset bodies run.

A heavy asset starts a job module from jobs/ through Dagster Pipes. With the kuberay backend
(the cluster), each run gets its own short-lived Ray cluster from a KubeRay RayJob, which KubeRay
deletes when the job ends. With the subprocess backend (tests, local dagster dev), the same module
runs as a local process and parallel_map falls back to a plain loop.
"""

import os
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import dagster as dg

SOURCE_DIR = Path(__file__).resolve().parent
RAY_VERSION = "2.61.0"


def parallel_map[T, R](function: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """Run function over items as Ray tasks when inside a Ray job, else one after another."""
    import ray  # noqa: PLC0415

    values = list(items)
    if not ray.is_initialized():
        return [function(value) for value in values]
    task = ray.remote(function)
    return ray.get([task.remote(value) for value in values])


def init_ray() -> None:
    """Connect to the job's Ray cluster; RAY_ADDRESS is only set inside a Ray job."""
    if "RAY_ADDRESS" in os.environ:
        import ray  # noqa: PLC0415

        ray.init()


def container(name: str, cpus: int, memory: str) -> dict[str, Any]:
    return {
        "name": name,
        # The pipeline image; when unset, dagster-ray uses the run's dagster/image tag
        "image": os.environ.get("PIPELINE_IMAGE"),
        "imagePullPolicy": "IfNotPresent",
        "workingDir": str(SOURCE_DIR),
        "env": [
            {"name": "PYTHONPATH", "value": str(SOURCE_DIR)},
            *[
                {"name": key, "value": os.environ[key]}
                for key in ("AWS_ENDPOINT_URL", "AWS_REGION", "STORE_URI")
                if key in os.environ
            ],
        ],
        "envFrom": [{"secretRef": {"name": "rustfs-credentials"}}],
        "resources": {
            "requests": {"cpu": str(cpus), "memory": memory},
            "limits": {"cpu": str(cpus), "memory": memory},
        },
    }


def ray_job_manifest(namespace: str, workers: int) -> dict[str, Any]:
    """Return a RayJob whose Ray cluster is deleted as soon as the job ends."""
    return {
        "apiVersion": "ray.io/v1",
        "kind": "RayJob",
        "metadata": {"namespace": namespace},
        "spec": {
            "shutdownAfterJobFinishes": True,
            "ttlSecondsAfterFinished": 60,
            "activeDeadlineSeconds": 3600,
            "rayClusterSpec": {
                "rayVersion": RAY_VERSION,
                # Clients need the token in the ray-auth-token Secret (RAY_AUTH_TOKEN in Dagster runs)
                "authOptions": {"mode": "token", "secretName": "ray-auth-token"},
                # KubeRay serves the head's dashboard on all interfaces, for job submission
                "headGroupSpec": {
                    "rayStartParams": {"num-cpus": "1"},
                    "template": {
                        "spec": {"containers": [container("ray-head", 1, "3Gi")]},
                    },
                },
                "workerGroupSpecs": [
                    {
                        "groupName": "workers",
                        "replicas": workers,
                        "minReplicas": workers,
                        "maxReplicas": workers,
                        "rayStartParams": {"num-cpus": "2"},
                        "template": {
                            "spec": {"containers": [container("ray-worker", 2, "4Gi")]},
                        },
                    },
                ],
            },
        },
    }


class JobRunner(dg.ConfigurableResource):
    """Run a jobs/ module for an asset and stream its logs and materializations back."""

    backend: Literal["subprocess", "kuberay"] = "subprocess"
    namespace: str = "ray"
    workers: int = 2

    def run(
        self,
        context: dg.AssetExecutionContext,
        module: str,
        extras: dict[str, Any],
    ) -> dg.PipesClientCompletedInvocation:
        if self.backend == "kuberay":
            from dagster_ray.kuberay import PipesKubeRayJobClient  # noqa: PLC0415

            return PipesKubeRayJobClient().run(
                context=context,
                ray_job=ray_job_manifest(self.namespace, self.workers),
                submit_job_params={"entrypoint": f"python -m {module}"},
                extras=extras,
            )
        return dg.PipesSubprocessClient(cwd=str(SOURCE_DIR)).run(
            context=context,
            command=[sys.executable, "-m", module],
            extras=extras,
        )
