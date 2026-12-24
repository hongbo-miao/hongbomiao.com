from unittest.mock import MagicMock, create_autospec

import main
import pytest
from transformers import training_args


class TestMain:
    def test_configures_and_runs_trainer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        trainer_class = create_autospec(main.PPOTrainer)
        monkeypatch.setattr(training_args, "is_torch_bf16_gpu_available", lambda: True)
        monkeypatch.setattr(main, "AutoModelForCausalLM", MagicMock())
        monkeypatch.setattr(main, "AutoModelForSequenceClassification", MagicMock())
        monkeypatch.setattr(main, "AutoTokenizer", MagicMock())
        monkeypatch.setattr(main, "load_dataset", MagicMock())
        monkeypatch.setattr(main, "PPOTrainer", trainer_class)

        main.main()

        assert trainer_class.call_args.kwargs["args"].num_ppo_epochs == 4
        assert trainer_class.call_args.kwargs["peft_config"].r == 32
        trainer_class.return_value.train.assert_called_once_with()
