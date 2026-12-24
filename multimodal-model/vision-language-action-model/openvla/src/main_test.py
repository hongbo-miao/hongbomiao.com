from unittest.mock import MagicMock

import main
import torch
from PIL import Image


class TestPredictAction:
    def test_returns_action_for_instruction(self) -> None:
        image = Image.new("RGB", (4, 4))
        processor = MagicMock()
        processor.return_value.to.return_value = {"input_ids": 1}
        model = MagicMock()
        model.predict_action.return_value = torch.arange(7)

        action = main.predict_action(model, processor, image, "pick up the object")

        processor.assert_called_once_with(
            "In: What action should the robot take to pick up the object?\nOut: ",
            image,
        )
        model.predict_action.assert_called_once_with(
            input_ids=1,
            unnorm_key="bridge_orig",
            do_sample=False,
        )
        assert action == [0, 1, 2, 3, 4, 5, 6]
