import importlib
import sys
from unittest.mock import MagicMock

import pytest


class TestMain:
    def test_runs_streaming_inference(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "test")
        monkeypatch.setitem(sys.modules, "sounddevice", MagicMock())
        main = importlib.import_module("main")
        inference = MagicMock()
        for name in (
            "SegmentationModel",
            "EmbeddingModel",
            "SpeakerDiarizationConfig",
            "SpeakerDiarization",
            "MicrophoneAudioSource",
            "RTTMWriter",
        ):
            monkeypatch.setattr(main, name, MagicMock())
        monkeypatch.setattr(main, "StreamingInference", lambda *_, **__: inference)

        main.main()

        inference.attach_observers.assert_called_once_with(main.RTTMWriter.return_value)
        inference.assert_called_once_with()
