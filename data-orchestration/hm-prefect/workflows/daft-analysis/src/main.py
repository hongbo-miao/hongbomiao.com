import boto3
import daft
import ray
from daft.catalog import Catalog
from prefect import flow


@flow
def hm_daft_analysis() -> None:
    ray_address = "ray://ray-cluster-head-svc.production-hm-ray-cluster.svc:10001"
    ray.init(
        ray_address,
        runtime_env={
            "pip": [
                "daft[aws,deltalake,ray]==0.7.26",
            ],
        },
    )
    daft.set_runner_ray(ray_address)

    database_name = "production_motor_db"
    catalog = Catalog.from_glue(database_name, client=boto3.client("glue"))
    df = catalog.get_table(f"{database_name}.motor_data").read()
    df = df.where(df["_event_id"] == "ad7953cd-6d49-4929-8180-99555bebc255")
    df.show(5)
