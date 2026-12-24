import numpy as np
import torch
from PIL import Image
from shared.image.utils.create_patch_image_state import create_patch_image_state
from transformers import DINOv3ViTConfig, DINOv3ViTModel


class TestCreatePatchImageState:
    def test_computes_normalized_patch_embeddings(self) -> None:
        model = DINOv3ViTModel(
            DINOv3ViTConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
            ),
        ).eval()

        state = create_patch_image_state(
            Image.new("RGB", (30, 20), "red"),
            model,
            torch.device("cpu"),
            patch_size=16,
        )

        assert (state["row_count"], state["column_count"]) == (2, 2)
        norms = np.linalg.norm(state["embeddings_normalized"], axis=1)
        assert np.allclose(norms, 1)
