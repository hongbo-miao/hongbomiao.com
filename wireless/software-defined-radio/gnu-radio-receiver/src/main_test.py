import importlib
import sys
from unittest.mock import MagicMock

import pytest


class FakeTopBlock:
    def __init__(self, name: str) -> None:
        self.name = name
        self.connect = MagicMock()


class TestMain:
    def test_connects_radio_to_audio(self, monkeypatch: pytest.MonkeyPatch) -> None:
        gnuradio = MagicMock()
        gnuradio.gr.top_block = FakeTopBlock
        monkeypatch.setitem(sys.modules, "gnuradio", gnuradio)
        monkeypatch.setitem(sys.modules, "gnuradio.filter", gnuradio.filter)

        receiver = importlib.import_module("main").RadioReceiver()

        receiver.connect.assert_called_once_with(
            receiver.sdr_source,
            receiver.channel_filter,
            receiver.fm_demodulator,
            receiver.audio_sink,
        )
        gnuradio.audio.sink.assert_called_once_with(48_000, "", True)  # noqa: FBT003
