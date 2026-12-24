import importlib
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import whisperx


class TestMain:
    def test_processes_full_audio_buffer(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setitem(sys.modules, "sounddevice", MagicMock())
        monkeypatch.setattr(whisperx, "load_model", MagicMock())
        monkeypatch.setattr(
            whisperx,
            "load_align_model",
            lambda **_: (MagicMock(), MagicMock()),
        )
        main = importlib.import_module("main")
        processor = main.WhisperXProcessor(
            "medium.en",
            main.SAMPLE_RATE,
            torch.device("cpu"),
        )
        transcribe = MagicMock()
        monkeypatch.setattr(processor, "_transcribe_with_whisperx", transcribe)
        monkeypatch.setattr(
            main.threading,
            "Thread",
            lambda target, args, **_: MagicMock(start=lambda: target(*args)),
        )
        audio = np.zeros((10 * main.SAMPLE_RATE, 1), dtype=np.float32)

        processor.audio_callback(audio, len(audio), {}, None)

        assert len(transcribe.call_args.args[0]) == 10 * main.SAMPLE_RATE
        assert len(processor.audio_buffer) == 0.5 * main.SAMPLE_RATE
