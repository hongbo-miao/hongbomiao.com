"""Embed an experiment's phase keyframes, one Ray task per video file."""

from assets import write_phase_embeddings
from compute import init_ray
from dagster_pipes import open_dagster_pipes
from experiments import get_experiment


def main() -> None:
    with open_dagster_pipes() as pipes:
        init_ray()
        experiment = get_experiment(pipes.get_extra("experiment_id"))
        pipes.report_asset_materialization(metadata=write_phase_embeddings(experiment))


if __name__ == "__main__":
    main()
