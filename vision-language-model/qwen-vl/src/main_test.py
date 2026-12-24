from unittest.mock import MagicMock

import main
import pytest
import torch


class TestMain:
    def test_describes_image(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        model = MagicMock()
        model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
        processor = MagicMock()
        processor.return_value.to.return_value = MagicMock(
            input_ids=torch.tensor([[1, 2]]),
        )
        processor.batch_decode.return_value = ["A dog on a beach."]
        monkeypatch.setattr(
            main.Qwen2_5_VLForConditionalGeneration,
            "from_pretrained",
            lambda *_, **__: model,
        )
        monkeypatch.setattr(
            main.AutoProcessor,
            "from_pretrained",
            lambda *_, **__: processor,
        )
        monkeypatch.setattr(main, "process_vision_info", lambda _: ([], None))

        main.main()

        [generated_ids] = processor.batch_decode.call_args.args[0]
        assert generated_ids.tolist() == [3, 4]
        assert "A dog on a beach." in caplog.text
