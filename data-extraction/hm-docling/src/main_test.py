from pathlib import Path
from types import SimpleNamespace

import main
import pytest
from docling.document_converter import DocumentConverter
from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.labels import DocItemLabel


class TestMain:
    def test_converts_pdf_to_markdown(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        document = DoclingDocument(name="report")
        document.add_text(label=DocItemLabel.TEXT, text="Hello world")
        monkeypatch.chdir(tmp_path)
        (tmp_path / "data").mkdir()
        (tmp_path / "data/report.pdf").touch()
        monkeypatch.setattr(
            DocumentConverter,
            "convert",
            lambda _converter, _path: SimpleNamespace(document=document),
        )

        main.main()

        assert (tmp_path / "data/report.md").read_text() == "Hello world"
