from unittest.mock import MagicMock

import main
import pytest


class TestMain:
    def test_logs_entities(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        model = MagicMock()
        model.predict_entities.return_value = [
            {"label": "person", "text": "Cristiano Ronaldo"},
        ]
        monkeypatch.setattr(main.GLiNER, "from_pretrained", lambda _name: model)

        main.main()

        assert "person: Cristiano Ronaldo" in caplog.text
