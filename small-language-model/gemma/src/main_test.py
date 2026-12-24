from unittest.mock import MagicMock

import main
import pytest
import torch
from transformers import Gemma3ForCausalLM, Gemma3TextConfig


class TestMain:
    def test_generates_response(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        model = Gemma3ForCausalLM(
            Gemma3TextConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            ),
        )
        tokenizer = MagicMock()
        tokenizer.return_value = {"input_ids": torch.tensor([[2, 3, 4]])}
        tokenizer.decode.return_value = "Gravity is a force."
        monkeypatch.setattr(main.AutoTokenizer, "from_pretrained", lambda _: tokenizer)
        monkeypatch.setattr(
            main.AutoModelForCausalLM,
            "from_pretrained",
            lambda _: model,
        )

        main.main()

        assert len(tokenizer.decode.call_args.args[0]) > 3
        assert "Response: Gravity is a force." in caplog.text
