from unittest.mock import MagicMock

import main
import pytest
import torch
from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM


class TestMain:
    def test_predicts_next_tokens(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            ),
        )
        tokenizer = MagicMock(eos_token_id=0)
        tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})
        tokenizer.decode.side_effect = lambda ids, **_: f"token-{int(ids[0])}"
        monkeypatch.setattr(main.AutoTokenizer, "from_pretrained", lambda _: tokenizer)
        monkeypatch.setattr(
            main.AutoModelForCausalLM,
            "from_pretrained",
            lambda _: model,
        )

        main.main()

        next_token = int(model(torch.tensor([[1, 2, 3]])).logits[0, -1].argmax())
        assert f"'token-{next_token}' (" in caplog.text
        assert len(tokenizer.decode.call_args.args[0]) > 3
