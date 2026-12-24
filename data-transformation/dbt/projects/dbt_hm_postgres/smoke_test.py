import json
from pathlib import Path

from dbt.cli.main import dbtRunner

PROFILE = {
    "dbt_hm_postgres": {
        "target": "test",
        "outputs": {
            "test": {
                "type": "postgres",
                "host": "localhost",
                "port": 5432,
                "user": "test",
                "password": "test",
                "dbname": "test",
                "schema": "public",
            },
        },
    },
}


class TestSmoke:
    def test_project_parses(self, tmp_path: Path) -> None:
        (tmp_path / "profiles.yml").write_text(json.dumps(PROFILE))

        result = dbtRunner().invoke(
            [
                "parse",
                "--profiles-dir",
                str(tmp_path),
                "--target-path",
                str(tmp_path),
                "--log-path",
                str(tmp_path),
            ],
        )

        assert result.success
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert "model.dbt_hm_postgres.my_second_dbt_model" in manifest["nodes"]
