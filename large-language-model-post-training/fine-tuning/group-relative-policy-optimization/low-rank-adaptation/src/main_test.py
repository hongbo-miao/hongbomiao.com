from unittest.mock import MagicMock, create_autospec

import main
import pytest
from transformers import training_args


class TestComputeReward:
    def test_scores_answers(self) -> None:
        rewards = main.compute_reward(
            completions=["So #### 8", "It is 8", "It is 9", "No idea"],
            prompts=[""] * 4,
            answer=["#### 8"] * 4,
        )

        assert rewards == [1.0, 0.5, -0.5, -1.0]


class TestMain:
    def test_configures_and_runs_trainer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        trainer_class = create_autospec(main.GRPOTrainer)
        monkeypatch.setattr(training_args, "is_torch_bf16_gpu_available", lambda: True)
        monkeypatch.setattr(main, "AutoModelForCausalLM", MagicMock())
        monkeypatch.setattr(main, "AutoTokenizer", MagicMock())
        monkeypatch.setattr(main, "load_dataset", MagicMock())
        monkeypatch.setattr(main, "GRPOTrainer", trainer_class)

        main.main()

        assert trainer_class.call_args.kwargs["args"].num_generations == 8
        assert trainer_class.call_args.kwargs["reward_funcs"] is main.compute_reward
        trainer_class.return_value.train.assert_called_once_with()
