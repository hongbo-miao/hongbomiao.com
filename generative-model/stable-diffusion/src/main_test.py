from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

from diffusers import StableDiffusionPipeline
from main import StableDiffusionGenerator
from PIL import Image


class TestStableDiffusionGenerator:
    def test_saves_generated_images(self, tmp_path: Path) -> None:
        pipe = create_autospec(StableDiffusionPipeline, instance=True)
        pipe.return_value = SimpleNamespace(images=[Image.new("RGB", (8, 8))])

        StableDiffusionGenerator.generate_images(
            pipe=pipe,
            prompt="A sunset",
            output_dir=tmp_path,
            inference_step_number=2,
        )

        assert pipe.call_args.kwargs["num_inference_steps"] == 2
        assert len(list(tmp_path.glob("*.png"))) == 1
