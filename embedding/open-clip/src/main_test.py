import importlib
from pathlib import Path

import numpy as np
import pytest
from lancedb.embeddings.open_clip import OpenClipEmbeddings
from PIL import Image


class TestMain:
    def test_finds_black_cat(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")

        def embed_image(_self: OpenClipEmbeddings, image: str | Image.Image) -> list:
            image = Image.open(image) if isinstance(image, str) else image
            red = np.asarray(image.convert("RGB")).mean() / 255
            return [red, 1 - red]

        monkeypatch.setattr(
            OpenClipEmbeddings,
            "__init__",
            super(OpenClipEmbeddings, OpenClipEmbeddings).__init__,
        )
        monkeypatch.setattr(OpenClipEmbeddings, "ndims", lambda _self: 2)
        monkeypatch.setattr(OpenClipEmbeddings, "generate_image_embedding", embed_image)
        monkeypatch.setattr(
            OpenClipEmbeddings,
            "generate_text_embeddings",
            lambda _self, _text: [0.0, 1.0],
        )
        main = importlib.import_module("main")
        monkeypatch.setattr(main, "sample", lambda uris, _count: uris)
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data/images").mkdir(parents=True)
        Image.new("RGB", (8, 8), "black").save("data/images/black_cat.jpg")
        Image.new("RGB", (8, 8), "white").save("data/images/samoyed_27.jpg")

        main.main()

        assert "Text search result 1: data/images/black_cat.jpg" in caplog.text
        assert "Image search result 1: data/images/samoyed_27.jpg" in caplog.text
