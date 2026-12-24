from types import SimpleNamespace
from unittest.mock import MagicMock

import main
import pytest


class TestMain:
    def test_logs_transcription(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        model = MagicMock()
        model.transcribe.return_value = [SimpleNamespace(text="hello world")]
        monkeypatch.setattr(
            main.nemo_asr.models.ASRModel,
            "from_pretrained",
            lambda **_: model,
        )

        main.main()

        assert "ASR Output: hello world" in caplog.text
        assert "Word count: 2" in caplog.text
