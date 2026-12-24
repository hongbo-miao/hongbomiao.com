import numpy as np
import pytest
from main import SAMPLE_RATE_HZ, SPEECH_THRESHOLD, VAD_WINDOW_SIZE, VadProcessor
from pyrnnoise import RNNoise


class TestVadProcessor:
    def test_silence_is_not_speech(self, caplog: pytest.LogCaptureFixture) -> None:
        silence = np.zeros(VAD_WINDOW_SIZE, dtype=np.float32)

        assert not VadProcessor.check_speech(
            silence,
            RNNoise(sample_rate=SAMPLE_RATE_HZ),
            VAD_WINDOW_SIZE,
            SPEECH_THRESHOLD,
        )
        assert not caplog.records
