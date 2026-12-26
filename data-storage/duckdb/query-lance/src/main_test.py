from pathlib import Path

import main
import pytest


class TestMain:
    def test_averages_review_scores(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")

        main.main(tmp_path / "products")

        assert "4.48" in caplog.text
