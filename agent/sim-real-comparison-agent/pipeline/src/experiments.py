"""
Experiment configs: everything specific to a platform (robot arm, car, drone, ...), a data source or a raw format.

The pipeline code is generic. Each experiment is one YAML file in EXPERIMENTS_DIR saying
where its raw data comes from (fetch), how to read it (format), which signals and cameras
it has, and how to segment, pair and compare its episodes.

An experiment's id is a UUIDv7, generated once (`just experiment-new`) and never changed, so
the same setup can be run as many experiments; its name is a label for people and agents.
"""

import hashlib
import os
import uuid
from functools import cache
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "experiments"
COMMAND_PREFIX = "cmd_"
DOMAINS = ("real", "sim")
# Source names appear in metadata, so keep them plain
NAME_PATTERN = r"^[a-z0-9][a-z0-9-]*$"
# Experiment ids are lowercase UUIDv7: time-ordered, and safe in episode ids, paths and SQL
EXPERIMENT_ID_PATTERN = (
    r"^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
# A relative path under raw/ for data uploaded straight into the store
UPLOAD_PATH_PATTERN = r"^[a-z0-9][a-z0-9_.-]*(/[a-z0-9][a-z0-9_.-]*)*$"


def new_experiment_id() -> str:
    return str(uuid.uuid7())


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fetch(Strict):
    """
    Where raw data comes from. The raw layer keeps it unchanged under raw/<raw_key>/.

    The key depends only on the data, not on the experiment, so experiments that read the same
    data at the same version share one copy.
    """

    kind: Literal["huggingface", "object_store", "store"]
    # huggingface: dataset repository and pinned revision
    repository: str | None = None
    revision: str | None = None
    allow_patterns: list[str] | None = None
    # object_store: an s3:// prefix to copy from, readable with the store's credentials
    uri: str | None = None
    # store: where under raw/ the data was uploaded, e.g. uploads/field-tests
    path: str | None = Field(default=None, pattern=UPLOAD_PATH_PATTERN)
    # Version folder in the raw layer; defaults to revision, so new data never overwrites old
    version: str | None = None

    @model_validator(mode="after")
    def check_kind(self) -> "Fetch":
        if self.kind == "huggingface" and not (self.repository and self.revision):
            message = "huggingface fetch needs repository and a pinned revision"
            raise ValueError(message)
        if self.kind == "object_store" and not (self.uri and self.version):
            message = "object_store fetch needs uri and version"
            raise ValueError(message)
        if self.kind == "store" and not (self.path and self.version):
            message = (
                "store fetch needs the path and version folder the data was uploaded to"
            )
            raise ValueError(message)
        return self

    @property
    def folder(self) -> str:
        return self.version or self.revision or "current"

    @property
    def raw_key(self) -> str:
        """Where this data lives under raw/: the same for every experiment that reads it."""
        if self.kind == "huggingface":
            key = f"huggingface/{self.repository}/{self.folder}"
            if self.allow_patterns:
                # A partial download is a different copy than the full repository
                patterns = "\n".join(sorted(self.allow_patterns)).encode()
                key += f"-files-{hashlib.sha256(patterns).hexdigest()[:8]}"
            return key
        if self.kind == "object_store":
            prefix = (self.uri or "").removeprefix("s3://").strip("/")
            return f"object_store/{prefix}/{self.folder}"
        return f"{self.path}/{self.folder}"


class DatasetRule(Strict):
    """Folders under the source root, matched per path segment with * and ?, that hold one domain."""

    domain: Literal["real", "sim"]
    glob: str


class SplitRule(Strict):
    """Mark episodes listed in a JSON file (relative to the source root) with a split name."""

    file: str
    key: str
    split: str = "holdout"
    domains: list[Literal["real", "sim"]] = ["real", "sim"]


class Source(Strict):
    name: str = Field(pattern=NAME_PATTERN)
    fetch: Fetch
    # A reader in formats/, e.g. lerobot_v3
    format: str
    datasets: list[DatasetRule]
    splits: list[SplitRule] = []
    # Format-specific settings, documented in each reader
    options: dict[str, Any] = {}


# What a signal measures, so tools can treat signals alike across platforms
Quantity = Literal[
    "position",
    "orientation",
    "linear_velocity",
    "angular_velocity",
    "joint_position",
    "joint_velocity",
    "force",
    "actuator",
    "other",
]


class Platform(Strict):
    """What recorded the data: a named platform and its category, e.g. mobile_manipulator, car, drone."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    category: str = Field(pattern=r"^[a-z][a-z0-9_]*$")


class Location(Strict):
    """A field in the raw data (a column or feature name) and, for vectors, the position in it."""

    path: str
    index: int | None = None


class SignalSpec(Strict):
    column: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    unit: str
    quantity: Quantity
    description: str
    state: Location
    command: Location | None = None


class Camera(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    # Video feature or image dataset in the raw data
    source: str


class Labels(Strict):
    # task_family is the first of these words found in the task text
    task_family_choices: list[str] = []
    # variant is the first regex group matched in the dataset folder name
    variant_pattern: str | None = None


class Segmentation(Strict):
    # A method in segmentation.py
    method: str = "whole_episode"
    params: dict[str, Any] = {}


class Pairing(Strict):
    signals: list[str]
    # Only pair real and sim episodes with the same value of this episodes column
    group_by: str | None = "task_family"
    per_real_episode: int = 3


class Comparison(Strict):
    # Default signals for compare_signals, find_divergence and the review job
    signals: list[str]
    # Phases whose length says little about the sim, e.g. idling before and after the task
    idle_phases: list[str] = []


class Experiment(Strict):
    id: str = Field(pattern=EXPERIMENT_ID_PATTERN)
    # Label for people and agents, unique among the loaded experiments; may change
    name: str = Field(min_length=1, max_length=200)
    description: str
    platform: Platform
    sources: list[Source]
    signals: list[SignalSpec]
    cameras: list[Camera] = []
    labels: Labels = Labels()
    segmentation: Segmentation = Segmentation()
    pairing: Pairing
    comparison: Comparison

    @model_validator(mode="after")
    def check_signal_names(self) -> "Experiment":
        known = set(self.columns())
        for name, used in (
            ("pairing.signals", self.pairing.signals),
            ("comparison.signals", self.comparison.signals),
        ):
            unknown = sorted(set(used) - known)
            if unknown:
                message = f"{self.id}: {name} has unknown signals {unknown}"
                raise ValueError(message)
        if len({source.name for source in self.sources}) != len(self.sources):
            message = f"{self.id}: source names must be unique"
            raise ValueError(message)
        return self

    def columns(self) -> list[str]:
        """Frame columns this experiment fills: states, then commands."""
        states = [signal.column for signal in self.signals]
        commands = [
            COMMAND_PREFIX + signal.column
            for signal in self.signals
            if signal.command is not None
        ]
        return states + commands

    def signal_dictionary(self) -> pa.Table:
        rows: list[dict] = []
        for signal in self.signals:
            kinds = [("state", signal.column, signal.state, signal.description)]
            if signal.command is not None:
                description = (
                    f"Commanded {signal.description[0].lower()}{signal.description[1:]}"
                )
                kinds.append(
                    (
                        "command",
                        COMMAND_PREFIX + signal.column,
                        signal.command,
                        description,
                    ),
                )
            rows.extend(
                {
                    "experiment_id": self.id,
                    "column": column,
                    "kind": kind,
                    "source_path": location.path,
                    "source_index": location.index,
                    "unit": signal.unit,
                    "quantity": signal.quantity,
                    "description": description,
                }
                for kind, column, location, description in kinds
            )
        return pa.Table.from_pylist(
            rows,
            schema=pa.schema(
                [
                    ("experiment_id", pa.string()),
                    ("column", pa.string()),
                    ("kind", pa.string()),
                    ("source_path", pa.string()),
                    ("source_index", pa.int64()),
                    ("unit", pa.string()),
                    ("quantity", pa.string()),
                    ("description", pa.string()),
                ],
            ),
        )


def experiments_dir() -> Path:
    return Path(os.environ.get("EXPERIMENTS_DIR", DEFAULT_EXPERIMENTS_DIR))


def load_experiment(path: Path) -> Experiment:
    return Experiment.model_validate(yaml.safe_load(path.read_text()))


@cache
def load_experiments(directory: Path | None = None) -> dict[str, Experiment]:
    folder = directory or experiments_dir()
    found = [load_experiment(path) for path in sorted(folder.glob("*.yaml"))]
    for field in ("id", "name"):
        values = [getattr(experiment, field) for experiment in found]
        duplicates = sorted({value for value in values if values.count(value) > 1})
        if duplicates:
            message = f"Experiments share the {field} {duplicates}; each needs its own"
            raise ValueError(message)
    return {experiment.id: experiment for experiment in found}


def get_experiment(id_or_name: str) -> Experiment:
    """Return an experiment by its id, or by its name."""
    experiments = load_experiments()
    if id_or_name in experiments:
        return experiments[id_or_name]
    by_name = {experiment.name: experiment for experiment in experiments.values()}
    if id_or_name in by_name:
        return by_name[id_or_name]
    known = sorted(f"{e.name} ({e.id})" for e in experiments.values())
    message = f"Unknown experiment {id_or_name}; known: {known}"
    raise KeyError(message)
