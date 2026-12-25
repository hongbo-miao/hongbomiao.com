import torch
from training.types.training_config import TrainingConfig
from training.utils.train_agent import train_agent


class TestTrainAgent:
    def test_trains_on_the_real_game(self) -> None:
        config = TrainingConfig(
            total_step_count=16,
            environment_count=2,
            rollout_step_count=8,
            epoch_count=1,
            minibatch_size=8,
        )

        network, _ = train_agent(config, torch.device("cpu"))
        logits, values = network(torch.zeros(1, 4, 84, 84))

        assert logits.shape == (1, 7)
        assert values.shape == (1,)
        assert torch.isfinite(logits).all()
