from pathlib import Path

import numpy as np
import pytest
import scipy.io.wavfile as wav
import webrtcvad
from main import SAMPLE_RATE_HZ, VadProcessor


class TestVadProcessor:
    def test_processes_audio_file(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        audio_path = tmp_path / "audio.wav"
        wav.write(audio_path, SAMPLE_RATE_HZ, np.zeros(SAMPLE_RATE_HZ, dtype=np.int16))

        VadProcessor.process_audio_file(audio_path, webrtcvad.Vad(1))

        assert "VAD error" not in caplog.text
        assert "Processing complete. Total segments: 1" in caplog.text
