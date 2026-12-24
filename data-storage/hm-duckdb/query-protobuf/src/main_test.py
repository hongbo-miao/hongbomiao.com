from unittest.mock import MagicMock

import duckdb
import main
import polars as pl
import pytest


class TestMain:
    def test_queries_motor_messages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        connect = MagicMock()
        connection = connect.return_value.__enter__.return_value
        connection.sql.return_value.pl.return_value = pl.DataFrame({"id": ["1"]})
        monkeypatch.setattr(duckdb, "connect", connect)

        main.main()

        connection.load_extension.assert_called_once_with("protobuf")
        assert "production.iot.Motor" in connection.sql.call_args.args[0]
