"""
Format readers, by name. A source's `format` picks one.

Add a format with a module exposing read(ReadContext) -> DatasetTables and an entry here;
see formats/base.py for what a reader returns.
"""

from collections.abc import Callable

from formats import lerobot_v3
from formats.base import DatasetTables, ReadContext

READERS: dict[str, Callable[[ReadContext], DatasetTables]] = {
    "lerobot_v3": lerobot_v3.read,
}


def reader(name: str) -> Callable[[ReadContext], DatasetTables]:
    if name not in READERS:
        message = f"Unknown format {name}; known: {sorted(READERS)}"
        raise KeyError(message)
    return READERS[name]
