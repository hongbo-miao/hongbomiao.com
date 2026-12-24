from unittest.mock import MagicMock

import main
import torch
from transformers import BatchEncoding, GPTNeoConfig, GPTNeoForCausalLM


class TestGenerateTextAndTime:
    def test_draft_model_keeps_generated_text(self) -> None:
        config = GPTNeoConfig(
            vocab_size=32,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            attention_types=[[["global"], 1]],
            bos_token_id=1,
            eos_token_id=0,
        )
        target_model = GPTNeoForCausalLM(config).eval()
        draft_model = GPTNeoForCausalLM(config).eval()
        tokenizer = MagicMock(eos_token_id=0)
        tokenizer.return_value = BatchEncoding(
            {
                "input_ids": torch.tensor([[2, 3, 4]]),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
            },
        )
        tokenizer.decode.side_effect = lambda tokens, **_: str(tokens.tolist())

        text, _ = main.generate_text_and_time(target_model, tokenizer, "Hi", "cpu")
        speculative_text, _ = main.generate_text_and_time(
            target_model,
            tokenizer,
            "Hi",
            "cpu",
            assistant_model=draft_model,
        )

        assert text == speculative_text
