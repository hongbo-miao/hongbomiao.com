"""
Fetchers copy a source's raw files, unchanged, into the raw layer.

A fetcher is one function per fetch kind: (fetch, filesystem, destination) -> None, where
destination is a folder on the store filesystem. Add a kind by adding a function here and
its name to experiments.Fetch.kind.
"""

import tempfile
from collections.abc import Callable

from experiments import Fetch
from huggingface_hub import snapshot_download
from pyarrow import fs


def copy_folder(
    source_filesystem: fs.FileSystem,
    source: str,
    destination_filesystem: fs.FileSystem,
    destination: str,
) -> None:
    fs.copy_files(
        source,
        destination,
        source_filesystem=source_filesystem,
        destination_filesystem=destination_filesystem,
    )


def from_huggingface(
    fetch: Fetch,
    filesystem: fs.FileSystem,
    destination: str,
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        snapshot_download(
            fetch.repository,
            repo_type="dataset",
            revision=fetch.revision,
            local_dir=directory,
            allow_patterns=fetch.allow_patterns,
        )
        # Hugging Face bookkeeping, not data
        local = fs.LocalFileSystem()
        for info in local.get_file_info(fs.FileSelector(directory)):
            if info.base_name == ".cache":
                continue
            copy_folder(
                local,
                info.path,
                filesystem,
                f"{destination}/{info.base_name}",
            )


def from_object_store(
    fetch: Fetch,
    filesystem: fs.FileSystem,
    destination: str,
) -> None:
    # Another bucket or prefix reachable with the store's credentials
    copy_folder(
        filesystem,
        (fetch.uri or "").removeprefix("s3://").rstrip("/"),
        filesystem,
        destination,
    )


def already_in_store(
    fetch: Fetch,  # noqa: ARG001
    filesystem: fs.FileSystem,
    destination: str,
) -> None:
    # Uploaded straight into the raw layer by another system; only check it is there
    if filesystem.get_file_info(destination).type != fs.FileType.Directory:
        message = f"Expected raw files at {destination}; upload them there first"
        raise FileNotFoundError(message)


FETCHERS: dict[str, Callable[[Fetch, fs.FileSystem, str], None]] = {
    "huggingface": from_huggingface,
    "object_store": from_object_store,
    "store": already_in_store,
}


def fetch_source(fetch: Fetch, filesystem: fs.FileSystem, destination: str) -> None:
    FETCHERS[fetch.kind](fetch, filesystem, destination)
