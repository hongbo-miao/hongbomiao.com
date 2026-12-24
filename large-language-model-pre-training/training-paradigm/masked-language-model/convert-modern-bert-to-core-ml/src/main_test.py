import main
import torch
from transformers import ModernBertConfig, ModernBertForMaskedLM


class TestConvertModernBert:
    def test_converts_to_core_ml(self) -> None:
        model = ModernBertForMaskedLM(
            ModernBertConfig(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                pad_token_id=0,
                bos_token_id=1,
                eos_token_id=2,
                cls_token_id=1,
                sep_token_id=2,
            ),
        ).eval()
        input_ids = torch.tensor([[1, 3, 4, 2]])
        attention_mask = torch.ones_like(input_ids)

        traced_model = main.trace_modern_bert_model(model, input_ids, attention_mask)
        core_ml_model = main.convert_to_core_ml_model(
            traced_model,
            input_ids,
            attention_mask,
        )

        description = core_ml_model.get_spec().description
        assert [feature.name for feature in description.input] == [
            "input_ids",
            "attention_mask",
        ]
        assert description.output[0].name == "logits"
