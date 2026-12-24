from pathlib import Path

import torch
from main import (
    DINOV2_FEATURE_DIMENSION,
    extract_dinov2_features,
    load_image,
    visualize_feature_comparison,
)
from PIL import Image


class FakeDinov2(torch.nn.Module):
    def forward_features(self, image_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        patch_count = (image_tensor.shape[-1] // 14) ** 2
        return {
            "x_norm_patchtokens": torch.rand(1, patch_count, DINOV2_FEATURE_DIMENSION),
        }


class TestFeatureComparison:
    def test_extracts_and_visualizes_features(self, tmp_path: Path) -> None:
        image_path = tmp_path / "image.png"
        output_path = tmp_path / "output.png"
        Image.new("RGB", (64, 48), "red").save(image_path)

        image_tensor, original_image = load_image(image_path, image_size=28)
        features = extract_dinov2_features(FakeDinov2(), image_tensor)
        visualize_feature_comparison(features, features, original_image, output_path)

        assert features.shape == (1, DINOV2_FEATURE_DIMENSION, 2, 2)
        assert output_path.stat().st_size > 0
