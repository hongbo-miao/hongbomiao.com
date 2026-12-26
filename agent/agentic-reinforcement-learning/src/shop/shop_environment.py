import sqlite3
from typing import Any

from shop.utils.build_database import build_database

NOTES = {
    "products": "price is in cents. Give prices in dollars: divide by 100.",
    "customers": "Rows with is_internal = 1 are staff accounts. Never count them: use is_internal = 0.",
}
MAX_ROW_COUNT = 5


class ShopEnvironment:
    """One attempt at one question. TRL offers every public method except `reset` to the model as a tool."""

    def __init__(self) -> None:
        self._connection = build_database()
        self._connection.set_progress_handler(self._stop_long_query, 100_000)
        self._reset_counts()

    def _reset_counts(self) -> None:
        self.has_read_notes = False
        self.has_queried = False
        self._progress_count = 0

    def _stop_long_query(self) -> bool:
        self._progress_count += 1
        return self._progress_count > 50

    def reset(self, **_: Any) -> None:  # noqa: ANN401
        self._reset_counts()

    def read_notes(self, table: str) -> str:
        """
        Read the notes on what the columns of a table mean.

        Args:
            table: The table name, products or customers.

        Returns:
            The notes.

        """
        if table not in NOTES:
            return "Error: no such table"
        self.has_read_notes = True
        return NOTES[table]

    def run_sql(self, query: str) -> str:
        """
        Run one SQLite query.

        Args:
            query: The SQL query.

        Returns:
            The rows.

        """
        self._progress_count = 0
        try:
            rows = self._connection.execute(query).fetchmany(MAX_ROW_COUNT)
        except (sqlite3.Error, sqlite3.Warning) as error:
            return f"Error: {error}"
        self.has_queried = True
        return (
            "\n".join(" | ".join(str(value)[:50] for value in row) for row in rows)
            or "No rows"
        )
