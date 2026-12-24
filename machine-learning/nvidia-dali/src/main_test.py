from pathlib import Path

import main
import pytest
from PIL import Image


class TestMain:
    def test_loads_and_resizes_images(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)
        image_directory = Path("data/class0")
        image_directory.mkdir(parents=True)
        Image.new("RGB", (32, 16)).save(image_directory / "image_0.jpg")

        main.main()

        assert "Image shape: torch.Size([2, 3, 224, 224])" in caplog.text
