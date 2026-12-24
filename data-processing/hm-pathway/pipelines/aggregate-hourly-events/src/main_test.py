import json
from pathlib import Path

import main
import pytest


class TestMain:
    def test_aggregates_events_by_hour(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)

        main.main()

        lines = (tmp_path / "output/output.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        results = sorted((row["event_count"], row["total_value"]) for row in rows)
        assert results == [(1, 60), (2, 90), (3, 60)]
