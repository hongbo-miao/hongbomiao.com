import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


class TestGenerateVideo:
    def test_generates_video_from_prompt(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Importing the real module downloads a gated model
        monkeypatch.setitem(sys.modules, "cosmos_predict2.inference", MagicMock())
        main = importlib.import_module("main")
        inference = MagicMock()
        inference.generate.return_value = [str(tmp_path / "video.mp4")]
        arguments = main.InferenceArguments(
            name="video",
            prompt="A robot in a warehouse",
            inference_type=main.InferenceType.TEXT2WORLD,
            num_output_frames=30,
            resolution="256,448",
        )

        output_paths = main.generate_video(inference, arguments, tmp_path)

        assert output_paths == [str(tmp_path / "video.mp4")]
        inference.generate.assert_called_once_with([arguments], tmp_path)
