import importlib
from pathlib import Path

import pytest
from lancedb.embeddings.imagebind import ImageBindEmbeddings


class TestImageBindSearch:
    def test_finds_media_by_text(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(ImageBindEmbeddings, "ndims", lambda _self: 2)
        monkeypatch.setattr(
            ImageBindEmbeddings,
            "compute_source_embeddings",
            lambda _self, images: [[float(i), 1.0] for i in range(len(images))],
        )
        monkeypatch.setattr(
            ImageBindEmbeddings,
            "compute_query_embeddings",
            lambda _self, _query: [[2.0, 1.0]],
        )
        main = importlib.import_module("main")
        monkeypatch.chdir(tmp_path)
        audio_paths = [Path(f"{i}.wav") for i in range(6)]
        image_paths = [Path(f"{i}.jpg") for i in range(6)]
        search_engine = main.ImageBindSearch()

        search_engine.initialize_database(audio_paths, image_paths)

        assert search_engine.search_by_text("A car") == (Path("2.jpg"), Path("2.wav"))
