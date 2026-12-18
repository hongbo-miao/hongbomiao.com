"""
Store upkeep, run daily: keep Lance tables fast and the store from growing without bound.

- Compact each table's small files and add rows written since the last run to its indexes.
- Remove table versions older than the retention, except tagged ones. A training run or finding
  that must keep reading an old version should tag it.
- Delete Rerun recordings the recording service cached more than N days ago; it rebuilds them on
  demand.
- Report raw data no experiment reads any more, and delete it only when asked.
"""

import json
from datetime import UTC, datetime, timedelta

import dagster as dg
import store
from experiments import load_experiments
from pyarrow import fs
from pydantic import Field


class MaintenanceConfig(dg.Config):
    keep_versions_days: int = Field(
        default=14,
        description="Remove table versions older than this, unless tagged",
    )
    recording_cache_days: int = Field(
        default=30,
        description="Delete cached recordings not written for this long",
    )
    delete_unused_raw: bool = Field(
        default=False,
        description="Delete raw data that no experiment config reads; otherwise only report it",
    )


def maintain_tables(context: dg.OpExecutionContext, keep_days: int) -> None:
    for layer, name in store.TABLES:
        try:
            dataset = store.open_table(layer, name)
        except (FileNotFoundError, ValueError, OSError):
            continue
        dataset.optimize.compact_files()
        dataset = store.ensure_indexes(store.open_table(layer, name))
        cleanup = dataset.cleanup_old_versions(
            older_than=timedelta(days=keep_days),
            error_if_tagged_old_versions=False,
        )
        context.log.info(
            f"{layer}/{name}: version {dataset.version}, "
            f"removed {cleanup.old_versions} old versions and {cleanup.bytes_removed} bytes",
        )


def expire_recordings(context: dg.OpExecutionContext, keep_days: int) -> None:
    filesystem, root = store.filesystem()
    selector = fs.FileSelector(f"{root}/derived/recordings", allow_not_found=True)
    cutoff = datetime.now(UTC) - timedelta(days=keep_days)
    expired = [
        info.path
        for info in filesystem.get_file_info(selector)
        if info.type == fs.FileType.File
        and info.mtime is not None
        and info.mtime.astimezone(UTC) < cutoff
    ]
    for path in expired:
        filesystem.delete_file(path)
    context.log.info(f"Deleted {len(expired)} cached recordings")


def unused_raw(context: dg.OpExecutionContext, *, delete: bool) -> None:
    filesystem, root = store.filesystem()
    used = {
        source.fetch.raw_key
        for experiment in load_experiments().values()
        for source in experiment.sources
    }
    selector = fs.FileSelector(f"{root}/raw/_index", allow_not_found=True)
    for info in filesystem.get_file_info(selector):
        if info.type != fs.FileType.File:
            continue
        with filesystem.open_input_stream(info.path) as stream:
            raw_key = json.loads(stream.read())["raw_key"]
        if raw_key in used:
            continue
        if delete:
            filesystem.delete_dir(f"{root}/raw/{raw_key}")
            filesystem.delete_file(info.path)
            context.log.info(f"Deleted unused raw data raw/{raw_key}")
        else:
            context.log.warning(f"No experiment reads raw/{raw_key}")


@dg.op
def maintain_store(context: dg.OpExecutionContext, config: MaintenanceConfig) -> None:
    maintain_tables(context, config.keep_versions_days)
    expire_recordings(context, config.recording_cache_days)
    unused_raw(context, delete=config.delete_unused_raw)


@dg.job(
    description="Compact tables, update indexes, remove old versions and stale caches",
)
def store_maintenance() -> None:
    maintain_store()


daily_store_maintenance = dg.ScheduleDefinition(
    job=store_maintenance,
    cron_schedule="0 3 * * *",
    default_status=dg.DefaultScheduleStatus.RUNNING,
)
