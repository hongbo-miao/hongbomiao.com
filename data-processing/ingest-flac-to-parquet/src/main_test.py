import importlib
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf


class TestMain:
    def test_converts_and_plays_audio(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data").mkdir()
        sf.write("data/audio.flac", np.tile([0.25, 0.75], (8, 1)), 16000)
        sounddevice = Mock()
        monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)

        importlib.import_module("main").main()

        assert sounddevice.play.call_args.args[0].tolist() == [0.5] * 8
        assert sounddevice.play.call_args.kwargs == {"samplerate": 16000}
