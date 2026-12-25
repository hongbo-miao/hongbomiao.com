from pathlib import Path

import main
import pytest
import torch
from safetensors.torch import save_file


@pytest.fixture
def weights_path(tmp_path: Path) -> Path:
    generator = torch.Generator().manual_seed(0)
    weights = 0.02 * torch.randn(512, 513, generator=generator)
    weights[0, :4] = torch.tensor([torch.nan, torch.inf, -torch.inf, -0.0])
    path = tmp_path / "model.safetensors"
    save_file(
        {
            "bf16": weights.to(torch.bfloat16),
            "fp16": weights.to(torch.float16),
            "fp32": weights,
            "scalar": torch.tensor(1.5),
            "token_ids": torch.arange(10),
        },
        path,
    )
    return path


class TestCompressWithZipnn:
    def test_restores_identical_weights(
        self,
        tmp_path: Path,
        weights_path: Path,
    ) -> None:
        compressed_path = tmp_path / "model.znn.safetensors"
        restored_path = tmp_path / "restored.safetensors"

        main.compress_with_zipnn(weights_path, compressed_path)
        main.restore_with_zipnn(compressed_path, restored_path)

        assert compressed_path.stat().st_size < 0.9 * weights_path.stat().st_size
        assert main.are_weights_identical(weights_path, restored_path)


class TestAreWeightsIdentical:
    def test_detects_changed_weight(self, tmp_path: Path) -> None:
        weights_path = tmp_path / "model.safetensors"
        changed_path = tmp_path / "changed.safetensors"
        save_file({"weights": torch.tensor([0.0, 1.0])}, weights_path)
        save_file({"weights": torch.tensor([-0.0, 1.0])}, changed_path)

        assert not main.are_weights_identical(weights_path, changed_path)
