import importlib

import lightning
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


class TestMain:
    def test_trains_one_batch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "test")
        monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "test")
        main = importlib.import_module("main")
        dataset = TensorDataset(torch.rand(2, 1, 28, 28), torch.tensor([0, 1]))
        autoencoder = main.LitAutoEncoder()
        trainer = lightning.Trainer(accelerator="cpu", fast_dev_run=True)

        trainer.fit(autoencoder, DataLoader(dataset))

        assert trainer.global_step == 1
        assert autoencoder(torch.rand(2, 28 * 28)).shape == (2, 3)
