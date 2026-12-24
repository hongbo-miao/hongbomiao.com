import importlib
import sys
from unittest.mock import MagicMock

import pytest


class TestMain:
    def test_finds_transmitted_tone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "SoapySDR", MagicMock())
        main = importlib.import_module("main")

        tone = main.build_tone(main.BUFFER_SAMPLE_COUNT)

        bin_width_hz = main.SAMPLE_RATE_HZ / main.BUFFER_SAMPLE_COUNT
        assert main.find_peak_frequency_hz(tone) == pytest.approx(
            main.TONE_FREQUENCY_HZ,
            abs=bin_width_hz,
        )
