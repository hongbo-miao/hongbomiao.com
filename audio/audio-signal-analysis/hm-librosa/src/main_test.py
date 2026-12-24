from pathlib import Path

import main
import numpy as np
import pytest
import soundfile as sf


class TestMain:
    def test_analyzes_audio_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        sample_rate = 22050
        time_data = np.arange(sample_rate * 2) / sample_rate
        audio_path = tmp_path / "audio.wav"
        sf.write(audio_path, 0.5 * np.sin(2 * np.pi * 440 * time_data), sample_rate)
        monkeypatch.setattr(main, "AUDIO_FILE_PATH", audio_path)
        monkeypatch.setattr(main, "OUTPUT_DIRECTORY_PATH", tmp_path / "output")

        main.main()

        assert {path.name for path in (tmp_path / "output").iterdir()} == {
            "chromagram.png",
            "mel_spectrogram.png",
            "mfcc.png",
            "waveform.png",
        }
