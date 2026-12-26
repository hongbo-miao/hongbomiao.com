from pathlib import Path
from unittest.mock import MagicMock, Mock

import cv2
import main
import numpy as np
import pytest
import supervision as sv


class TestMain:
    def test_draws_detections(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        image_path = tmp_path / "image.png"
        cv2.imwrite(str(image_path), np.zeros((64, 64, 3), dtype=np.uint8))
        detections = sv.Detections(
            xyxy=np.array([[10, 10, 50, 50]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        show_image = Mock()
        model = MagicMock(names={0: "cat"})
        monkeypatch.setattr(main, "YOLO", lambda _path: model)
        monkeypatch.setattr(sv.Detections, "from_ultralytics", lambda _: detections)
        monkeypatch.setattr(main, "generate_random_color", lambda _: (0, 255, 0))
        monkeypatch.setattr(cv2, "imshow", show_image)
        monkeypatch.setattr(cv2, "waitKey", Mock())

        main.main(Path("yolo12n.pt"), image_path)

        image = show_image.call_args.args[1]
        assert image[10, 30].tolist() == [0, 255, 0]
        assert image[30, 30].tolist() == [0, 0, 0]
