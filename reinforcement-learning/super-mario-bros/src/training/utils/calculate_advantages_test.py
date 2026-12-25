import torch
from training.types.rollout import Rollout
from training.utils.calculate_advantages import calculate_advantages


class TestCalculateAdvantages:
    def test_stops_at_the_end_of_an_episode(self) -> None:
        zeros = torch.zeros(3, 1)
        rollout = Rollout(
            observations=zeros,
            actions=zeros,
            log_probabilities=zeros,
            rewards=torch.tensor([[1.0], [2.0], [3.0]]),
            values=torch.tensor([[1.0], [1.0], [1.0]]),
            dones=torch.tensor([[0.0], [1.0], [0.0]]),
            final_values=torch.tensor([4.0]),
        )

        advantages = calculate_advantages(rollout, discount_factor=0.5, gae_lambda=0.5)

        # Step 2: 3 + 0.5 * 4 - 1 = 4
        # Step 1: 2 - 1 = 1, the episode ends here
        # Step 0: 1 + 0.5 * 1 - 1 + 0.25 * 1 = 0.75
        assert advantages.flatten().tolist() == [0.75, 1.0, 4.0]
