import importlib
import sys
from unittest.mock import MagicMock

import pytest


class TestMain:
    def test_generates_response(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # mlx only installs on macOS
        monkeypatch.setitem(sys.modules, "mlx_lm", MagicMock())
        main = importlib.import_module("main")
        caplog.set_level("INFO")
        tokenizer = MagicMock()
        generate = MagicMock(return_value="Hello, I am a model.")
        monkeypatch.setattr(main, "load", lambda _: (MagicMock(), tokenizer))
        monkeypatch.setattr(main, "generate", generate)

        main.main()

        chat_prompt = tokenizer.apply_chat_template.return_value
        assert generate.call_args.kwargs["prompt"] == chat_prompt
        assert "Hello, I am a model." in caplog.text
