import torch
from models.mixture_of_experts import MixtureOfExperts


class TestMixtureOfExperts:
    def test_routes_tokens_through_experts(self) -> None:
        model = MixtureOfExperts(
            input_dimension=4,
            hidden_dimension=8,
            output_dimension=6,
            expert_count=3,
            top_k=2,
        )

        output, load_balance_loss = model(torch.rand(2, 5, 4))
        (output.sum() + load_balance_loss).backward()

        assert output.shape == (2, 5, 6)
        assert load_balance_loss > 0
        assert model.router_weight.weight.grad.abs().sum() > 0
