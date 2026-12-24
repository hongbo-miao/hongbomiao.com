from unittest.mock import Mock

import main
import matplotlib.pyplot as plt
import numpy as np
import pytest


class TestMain:
    def test_surrogate_matches_true_function(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(plt, "show", Mock())

        main.main()

        true_line, surrogate_line = plt.gca().get_lines()
        np.testing.assert_allclose(
            surrogate_line.get_ydata(),
            true_line.get_ydata(),
            atol=1.5,
        )
