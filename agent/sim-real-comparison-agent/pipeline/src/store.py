import hashlib
import os

import lance
import pyarrow as pa
from pyarrow import fs

# STORE_URI is s3://sim-real-store in the cluster; tests point it at a local folder
DEFAULT_STORE_URI = "s3://sim-real-store"
# Every Lance table, by layer; the MCP server and Grafana have the same list
TABLES = (
    ("canonical", "experiments"),
    ("canonical", "episodes"),
    ("canonical", "frames"),
    ("canonical", "video_refs"),
    ("canonical", "signal_dictionary"),
    ("derived", "phases"),
    ("derived", "events"),
    ("derived", "pairs"),
    ("derived", "phase_embeddings"),
    ("derived", "episode_cards"),
    ("derived", "phase_stats"),
    ("derived", "signal_stats"),
    ("derived", "findings"),
)
# Columns readers look rows up by; each table gets a BTREE index on the ones it has
INDEXED_COLUMNS = ("experiment_id", "episode_id", "real_episode_id", "sim_episode_id")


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


def to_uri(path: str) -> str:
    """Turn a path on filesystem() back into a URI readers outside Python understand."""
    return f"s3://{path}" if is_object_store() else path


def table_uri(layer: str, name: str) -> str:
    return f"{store_uri()}/{layer}/{name}.lance"


def ensure_indexes(dataset: lance.LanceDataset) -> lance.LanceDataset:
    """Index the lookup columns a table has, and add newly written rows to existing indexes."""
    existing = {index.name for index in dataset.describe_indices()}
    for column in INDEXED_COLUMNS:
        name = f"{column}_idx"
        if column in dataset.schema.names and name not in existing:
            dataset.create_scalar_index(column, "BTREE", name=name)
    dataset.optimize.optimize_indices()
    return lance.dataset(dataset.uri, storage_options=storage_options())


def write_table(layer: str, name: str, table: pa.Table) -> lance.LanceDataset:
    # Each materialization rewrites the table as a new Lance version, so older versions stay readable
    return ensure_indexes(
        lance.write_dataset(
            table,
            table_uri(layer, name),
            mode="overwrite",
            storage_options=storage_options(),
        ),
    )


def conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Give `table` every column of `schema`, in its order and types; missing ones are null."""
    columns = [
        table[field.name].cast(field.type)
        if field.name in table.column_names
        else pa.nulls(len(table), field.type)
        for field in schema
    ]
    return pa.Table.from_arrays(columns, schema=schema)


def replace_experiment(
    layer: str,
    name: str,
    table: pa.Table,
    experiment_id: str,
) -> lance.LanceDataset:
    """
    Replace one experiment's rows in a table shared by all experiments.

    Columns another experiment does not have stay null for it, so one table can hold platforms
    with different signals. Experiment ids are UUIDs, checked by experiments.Experiment.
    """
    uri = table_uri(layer, name)
    try:
        dataset = open_table(layer, name)
    except (FileNotFoundError, ValueError, OSError):
        return ensure_indexes(
            lance.write_dataset(
                table,
                uri,
                mode="create",
                storage_options=storage_options(),
            ),
        )
    dataset.delete(f"experiment_id = '{experiment_id}'")
    new_fields = [
        field for field in table.schema if field.name not in dataset.schema.names
    ]
    if new_fields:
        dataset.add_columns(new_fields)
        dataset = open_table(layer, name)
    if len(table) == 0:
        return ensure_indexes(dataset)
    return ensure_indexes(
        lance.write_dataset(
            conform(table, dataset.schema),
            uri,
            mode="append",
            storage_options=storage_options(),
        ),
    )


def read_experiment(layer: str, name: str, experiment_id: str) -> pa.Table:
    return open_table(layer, name).to_table(filter=f"experiment_id = '{experiment_id}'")


def open_table(layer: str, name: str) -> lance.LanceDataset:
    return lance.dataset(table_uri(layer, name), storage_options=storage_options())


def read_table(layer: str, name: str) -> pa.Table:
    return open_table(layer, name).to_table()


def raw_index_path(raw_key: str) -> str:
    """Where the raw layer records that it holds raw_key, so upkeep never lists all of raw/."""
    _, root = filesystem()
    digest = hashlib.sha256(raw_key.encode()).hexdigest()[:32]
    return f"{root}/raw/_index/{digest}.json"
