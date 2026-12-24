import torch
from evaluate import evaluate
from model.net import Net
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from train import train


class TestSmoke:
    def test_trains_and_evaluates_network(self) -> None:
        dataset = TensorDataset(torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 2, 3]))
        data_loader = DataLoader(dataset, batch_size=2)
        net = Net()
        optimizer = optim.Adam(net.parameters())

        loss = train(net, data_loader, "cpu", optimizer, nn.CrossEntropyLoss())

        assert loss > 0
        assert 0 <= evaluate(net, data_loader, "cpu") <= 1
