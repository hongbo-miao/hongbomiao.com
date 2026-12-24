from unittest.mock import MagicMock, create_autospec

import main
import pytest
from transformers import training_args


class TestMain:
    def test_configures_and_runs_trainer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        trainer_class = create_autospec(main.SFTTrainer)
        auto_model = MagicMock()
        monkeypatch.setattr(training_args, "is_torch_bf16_gpu_available", lambda: True)
        monkeypatch.setattr(main, "AutoModelForCausalLM", auto_model)
        monkeypatch.setattr(main, "AutoTokenizer", MagicMock())
        monkeypatch.setattr(main, "load_dataset", MagicMock())
        monkeypatch.setattr(main, "SFTTrainer", trainer_class)

        main.main()

        model_arguments = auto_model.from_pretrained.call_args.kwargs
        assert model_arguments["quantization_config"].load_in_4bit
        assert trainer_class.call_args.kwargs["args"].gradient_checkpointing
        trainer_class.return_value.train.assert_called_once_with()
