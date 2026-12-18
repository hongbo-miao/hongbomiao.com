"""Read an experiment's raw data into the Canonical tables, one Ray task per dataset folder."""

from assets import write_canonical_tables
from compute import init_ray
from dagster_pipes import open_dagster_pipes
from experiments import get_experiment


def main() -> None:
    with open_dagster_pipes() as pipes:
        init_ray()
        experiment = get_experiment(pipes.get_extra("experiment_id"))
        for name, metadata in write_canonical_tables(experiment).items():
            pipes.report_asset_materialization(
                asset_key=f"canonical/{name}",
                metadata=metadata,
            )


if __name__ == "__main__":
    main()
