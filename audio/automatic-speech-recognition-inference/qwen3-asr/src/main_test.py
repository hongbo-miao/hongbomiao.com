from types import SimpleNamespace
from unittest.mock import create_autospec

import main
import pytest


class TestMain:
    def test_logs_transcription(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        model = create_autospec(main.Qwen3ASRModel, instance=True)
        model.transcribe.return_value = [
            SimpleNamespace(language="English", text="hello", time_stamps=["0.0-0.5"]),
        ]
        monkeypatch.setattr(
            main.Qwen3ASRModel,
            "from_pretrained",
            lambda *_, **__: model,
        )

        main.main()

        assert "Language: English" in caplog.text
        assert "Text: hello" in caplog.text
        assert "0.0-0.5" in caplog.text
