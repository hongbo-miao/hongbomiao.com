from unittest.mock import create_autospec

import awswrangler as wr
import main
import pandas as pd
import pytest


class TestMain:
    def test_queries_motor_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        read_sql_query = create_autospec(
            wr.athena.read_sql_query,
            return_value=pd.DataFrame({"current": [1.0]}),
        )
        monkeypatch.setattr(wr.athena, "read_sql_query", read_sql_query)

        main.main()

        read_sql_query.assert_called_once_with(
            "select * from motor limit 10;",
            database="production_hm_iot_db",
        )
