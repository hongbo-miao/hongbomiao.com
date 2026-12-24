from pathlib import Path

import onnx
import pytest
from ultralytics import YOLO


class TestSmoke:
    def test_exports_valid_onnx_model(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)

        onnx_path = YOLO("yolo12n.yaml").export(format="onnx", imgsz=32)

        onnx.checker.check_model(onnx.load(onnx_path))
