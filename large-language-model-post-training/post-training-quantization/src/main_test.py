import main
import pytest
import torch
from torch import nn


class TestRunInt8Quantization:
    def test_quantizes_and_benchmarks_model(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        model = nn.Sequential(nn.Linear(64, 64))
        monkeypatch.setattr(
            main,
            "get_sam_model",
            lambda *_: (model, torch.rand(2, 64)),
        )
        monkeypatch.setattr(torch, "compile", lambda model, **_: model)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

        result = main.run_int8_quantization("data", "vit_h", "model.pth", 2, True)  # noqa: FBT003

        assert result["time"] > 0
        assert type(model[0].weight).__name__ != "Parameter"
