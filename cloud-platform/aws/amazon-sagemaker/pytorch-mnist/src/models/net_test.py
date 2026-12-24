import torch
from models.net import Net


class TestNet:
    def test_predicts_digit_log_probabilities(self) -> None:
        net = Net().eval()

        output = net(torch.zeros(2, 1, 28, 28))

        assert output.shape == (2, 10)
        assert torch.allclose(output.exp().sum(dim=1), torch.ones(2))
