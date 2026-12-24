from unittest.mock import Mock

import main
import pytest


class TestMain:
    def test_classifies_text_repeatedly(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        classifier = Mock()
        monkeypatch.setattr(main, "ITERATION_COUNT", 3)
        monkeypatch.setattr(main, "pipeline", lambda *_, **__: classifier)

        main.main()

        assert classifier.call_count == 3
        assert "Total time for 3 iterations" in caplog.text
