from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import main
import pytest
from faster_whisper import WhisperModel


class TestMain:
    def test_writes_transcription(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        whisper_model = create_autospec(WhisperModel)
        whisper_model.return_value.transcribe.return_value = (
            [
                SimpleNamespace(start=0.0, end=1.0, text="Hello"),
                SimpleNamespace(start=1.0, end=2.0, text="world"),
            ],
            SimpleNamespace(language="en", language_probability=1.0),
        )
        monkeypatch.setattr(main, "WhisperModel", whisper_model)
        transcription_path = tmp_path / "transcription.txt"

        main.main(tmp_path / "audio.mp3", transcription_path)

        assert transcription_path.read_text() == "Hello world"
