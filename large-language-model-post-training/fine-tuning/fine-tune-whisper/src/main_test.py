from types import SimpleNamespace
from unittest.mock import MagicMock

import main
import numpy as np
import torch
from transformers import BatchEncoding, WhisperFeatureExtractor


class TestDataPreparation:
    def test_builds_training_batch(self) -> None:
        tokenizer = MagicMock()
        tokenizer.return_value.input_ids = [7, 8]
        tokenizer.pad.return_value = BatchEncoding(
            {
                "input_ids": torch.tensor([[7, 8, 0]]),
                "attention_mask": torch.tensor([[1, 1, 0]]),
            },
        )
        processor = SimpleNamespace(
            feature_extractor=WhisperFeatureExtractor(),
            tokenizer=tokenizer,
        )
        example = {
            "audio": {"array": np.zeros(16_000), "sampling_rate": 16_000},
            "sentence": "Bonjour",
        }

        features = main.preprocess_function(example, processor)
        batch = main.DataCollator(processor, decoder_start_token_id=1)([features])

        assert tokenizer.call_args.args[0] == "Bonjour"
        assert batch["input_features"].shape == (1, 80, 3000)
        assert batch["labels"].tolist() == [[7, 8, -100]]
