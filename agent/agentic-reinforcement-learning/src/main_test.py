from pathlib import Path
from unittest.mock import create_autospec

import main
import pytest
from shop.shop_environment import ShopEnvironment
from transformers import TrainerState


class TestMain:
    def test_measures_before_and_after_training(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        trainer_class = create_autospec(main.GRPOTrainer)
        trainer = trainer_class.return_value
        trainer.state = TrainerState()
        monkeypatch.setattr(main, "GRPOTrainer", trainer_class)
        monkeypatch.setattr(main, "OUTPUT_DIRECTORY", tmp_path)

        main.main()

        arguments = trainer_class.call_args.kwargs
        train_prompts = [str(prompt) for prompt in arguments["train_dataset"]["prompt"]]
        test_prompts = [str(prompt) for prompt in arguments["eval_dataset"]["prompt"]]
        assert not set(train_prompts) & set(test_prompts)
        assert arguments["environment_factory"] is ShopEnvironment
        assert [call[0] for call in trainer.method_calls][:3] == [
            "evaluate",
            "train",
            "evaluate",
        ]
