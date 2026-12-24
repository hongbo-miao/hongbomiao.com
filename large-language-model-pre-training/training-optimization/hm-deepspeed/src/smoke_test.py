import torch
from models.simple_neural_network import SimpleNeuralNetwork
from torch import nn
from utils.create_synthetic_dataset import create_synthetic_dataset


class TestSmoke:
    def test_trains_on_synthetic_dataset(self) -> None:
        torch.manual_seed(42)
        inputs, targets = create_synthetic_dataset(8, 4, 2).tensors
        model = SimpleNeuralNetwork(4, 16, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        losses = []

        for _ in range(10):
            loss = nn.functional.mse_loss(model(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0]
