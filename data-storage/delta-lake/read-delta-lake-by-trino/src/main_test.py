import importlib
from unittest.mock import MagicMock

import pytest
from sqlalchemy.engine import make_url


class TestMain:
    def test_queries_all_motor_tables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ENVIRONMENT", "test")
        main = importlib.import_module("main")
        create_engine = MagicMock()
        connection = create_engine.return_value.connect.return_value.__enter__
        execute = connection.return_value.execute
        execute.return_value.fetchall.return_value = [(1, 2.0, 3.0, 4.0)]
        execute.return_value.keys.return_value = [
            "_time",
            "current",
            "voltage",
            "temperature",
        ]
        monkeypatch.setattr(main, "create_engine", create_engine)

        main.main()

        assert make_url(create_engine.call_args.args[0]).drivername == "trino"
        for suffix in "0123456789abcdef":
            assert f"motor_data_{suffix}" in str(execute.call_args.args[0])
