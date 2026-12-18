"""Read access to the Lance store, and the filesystem cached recordings are written to."""

import os

import lance
import pyarrow as pa
from pyarrow import fs

# STORE_URI is s3://sim-real-store in the cluster; tests point it at a local folder
DEFAULT_STORE_URI = "s3://sim-real-store"


def store_uri() -> str:
    return os.environ.get("STORE_URI", DEFAULT_STORE_URI).rstrip("/")


def is_object_store() -> bool:
    return store_uri().startswith("s3://")


def storage_options() -> dict[str, str]:
    if not is_object_store():
        return {}
    endpoint = os.environ["AWS_ENDPOINT_URL"]
    return {
        "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
        "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
        "aws_endpoint": endpoint,
        "aws_region": os.environ.get("AWS_REGION", "us-west-2"),
        "allow_http": str(endpoint.startswith("http://")).lower(),
    }


def filesystem() -> tuple[fs.FileSystem, str]:
    """Return the store's filesystem and the store root as a path on it."""
    uri = store_uri()
    if not is_object_store():
        return fs.LocalFileSystem(), uri
    scheme, host = os.environ["AWS_ENDPOINT_URL"].split("://", 1)
    s3 = fs.S3FileSystem(
        access_key=os.environ["AWS_ACCESS_KEY_ID"],
        secret_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        endpoint_override=host,
        scheme=scheme,
        region=os.environ.get("AWS_REGION", "us-west-2"),
    )
    return s3, uri.removeprefix("s3://")


def table_uri(layer: str, name: str) -> str:
    return f"{store_uri()}/{layer}/{name}.lance"


def open_table(layer: str, name: str) -> lance.LanceDataset:
    return lance.dataset(table_uri(layer, name), storage_options=storage_options())


def read_table(layer: str, name: str) -> pa.Table:
    return open_table(layer, name).to_table()


def read_experiment(layer: str, name: str, experiment_id: str) -> pa.Table:
    return open_table(layer, name).to_table(filter=f"experiment_id = '{experiment_id}'")
