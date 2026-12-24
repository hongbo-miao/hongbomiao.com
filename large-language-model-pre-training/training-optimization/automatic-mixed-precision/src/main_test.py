from pathlib import Path

import main
import pytest
import torch


class TestCheckpoint:
    def test_restores_trained_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(torch.nn.Module, "cuda", lambda module: module)
        for name in ("reset_peak_memory_stats", "synchronize"):
            monkeypatch.setattr(torch.cuda, name, lambda: None)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
        model = main.create_model(4, 2, num_layers=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scaler = main.train_mixed_precision(
            model,
            optimizer,
            torch.nn.MSELoss(),
            [torch.rand(3, 4)],
            [torch.rand(3, 2)],
            epochs=1,
            device="cpu",
        )

        main.save_checkpoint(
            model,
            optimizer,
            scaler,
            tmp_path / "checkpoint.pt",
        )
        checkpoint = torch.load(tmp_path / "checkpoint.pt")
        restored_model = main.create_model(4, 2, num_layers=2)
        main.load_checkpoint(restored_model, optimizer, scaler, checkpoint)

        inputs = torch.rand(1, 4)
        assert torch.equal(restored_model(inputs), model(inputs))
