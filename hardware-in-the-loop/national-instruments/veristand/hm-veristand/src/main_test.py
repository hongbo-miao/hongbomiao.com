import importlib
import sys
from unittest.mock import MagicMock

import pytest


class TestMain:
    def test_saves_and_runs_sequence(self, monkeypatch: pytest.MonkeyPatch) -> None:
        niveristand = MagicMock()
        niveristand.nivs_rt_sequence = lambda sequence: sequence
        niveristand.NivsParam = MagicMock(
            return_value=niveristand.nivs_rt_sequence,
        )
        monkeypatch.setitem(sys.modules, "niveristand", niveristand)
        monkeypatch.setitem(sys.modules, "niveristand.clientapi", niveristand)
        monkeypatch.setitem(sys.modules, "niveristand.library", niveristand)
        main = importlib.import_module("main")

        main.main("sequences")

        tools = niveristand.realtimesequencetools
        tools.save_py_as_rtseq.assert_called_once_with(
            main.run_engine_demo,
            "sequences",
        )
        niveristand.ChannelReference.assert_any_call("Aliases/EnginePower")
        tools.run_py_as_rtseq.assert_called_once_with(main.run_engine_demo)
