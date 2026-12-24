from unittest.mock import MagicMock, create_autospec

import main
import pytest
from transformers import training_args


class TestMain:
    def test_configures_and_runs_trainer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        trainer_class = create_autospec(main.SFTTrainer)
        monkeypatch.setattr(training_args, "is_torch_bf16_gpu_available", lambda: True)
        monkeypatch.setattr(main, "AutoModelForCausalLM", MagicMock())
        monkeypatch.setattr(main, "AutoTokenizer", MagicMock())
        monkeypatch.setattr(main, "load_dataset", MagicMock())
        monkeypatch.setattr(main, "SFTTrainer", trainer_class)

        main.main()

        assert trainer_class.call_args.kwargs["args"].max_length == 1024
        assert trainer_class.call_args.kwargs["peft_config"].r == 32
        trainer_class.return_value.train.assert_called_once_with()
        trainer_class.return_value.save_model.assert_called_once_with("output")
