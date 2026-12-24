from unittest.mock import MagicMock

import main
import pytest
import torch
from transformers import BatchEncoding, BertConfig, BertForMaskedLM


class TestMain:
    def test_predicts_masked_tokens(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        model = BertForMaskedLM(
            BertConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
            ),
        )
        model.eval()
        tokenizer = MagicMock(mask_token_id=4)
        tokenizer.return_value = BatchEncoding(
            {"input_ids": torch.tensor([[1, 4, 5, 4, 2]])},
        )
        tokenizer.decode.side_effect = lambda ids: f"token-{int(ids[0])}"
        monkeypatch.setattr(
            main.AutoTokenizer,
            "from_pretrained",
            lambda *_, **__: tokenizer,
        )
        monkeypatch.setattr(
            main.AutoModelForMaskedLM,
            "from_pretrained",
            lambda *_, **__: model,
        )

        main.main()

        logits = model(torch.tensor([[1, 4, 5, 4, 2]])).logits[0]
        for mask_index, position in enumerate([1, 3]):
            message_index = caplog.messages.index(f"[MASK] {mask_index}:")
            token = f"token-{int(logits[position].argmax())}"
            assert caplog.messages[message_index + 1].startswith(f"  {token} (")
