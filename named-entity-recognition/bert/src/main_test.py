from unittest.mock import Mock

import main
import pytest


class TestMain:
    def test_logs_entities(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        entity = {"entity_group": "PER", "word": "Cristiano Ronaldo", "score": 0.99}
        monkeypatch.setattr(main.AutoTokenizer, "from_pretrained", Mock())
        monkeypatch.setattr(
            main.AutoModelForTokenClassification,
            "from_pretrained",
            Mock(),
        )
        monkeypatch.setattr(main, "pipeline", lambda *_, **__: lambda _text: [entity])

        main.main()

        assert "PER: Cristiano Ronaldo (confidence: 0.990)" in caplog.text
