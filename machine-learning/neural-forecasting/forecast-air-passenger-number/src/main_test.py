from typing import Any
from unittest.mock import Mock

import main
import matplotlib.pyplot as plt
import pytest
from neuralforecast.models import LSTM, NHITS


class TestMain:
    def test_plots_forecast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def build_quick_model(model: type) -> Any:  # noqa: ANN401
            return lambda **kwargs: model(**{**kwargs, "max_steps": 10})

        show = Mock()
        monkeypatch.setattr(main, "LSTM", build_quick_model(LSTM))
        monkeypatch.setattr(main, "NHITS", build_quick_model(NHITS))
        monkeypatch.setattr(plt, "show", show)

        main.main()

        show.assert_called_once()
        labels = [line.get_label() for line in plt.gca().get_lines()]
        assert labels == ["y", "LSTM", "NHITS"]
