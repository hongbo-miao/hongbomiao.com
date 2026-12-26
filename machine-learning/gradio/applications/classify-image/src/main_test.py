from unittest.mock import create_autospec

import httpx
import main
import pytest
import torch
from PIL import Image


class TestMain:
    def test_predicts_label_scores(self, monkeypatch: pytest.MonkeyPatch) -> None:
        interface = create_autospec(main.gr.Interface)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48, 1000))
        model.requires_grad_(requires_grad=False)
        torch.nn.init.zeros_(model[1].weight)
        torch.nn.init.zeros_(model[1].bias)[7] = 1
        labels = "\n".join(f"label-{i}" for i in range(1000))
        monkeypatch.setattr(main.gr, "Interface", interface)
        monkeypatch.setattr(main.torch.hub, "load", lambda *_, **__: model)
        monkeypatch.setattr(
            main.httpx,
            "get",
            lambda _url: httpx.Response(200, text=labels),
        )

        main.main()
        scores = interface.call_args.kwargs["fn"](Image.new("RGB", (4, 4)))

        interface.return_value.launch.assert_called_once()
        assert len(scores) == 1000
        assert max(scores, key=scores.get) == "label-7"
