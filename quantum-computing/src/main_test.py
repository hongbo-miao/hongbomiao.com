from unittest.mock import Mock

import main
import matplotlib.pyplot as plt
import pytest


class TestMain:
    def test_bell_state_is_entangled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(plt, "show", Mock())

        main.main()

        values = dict(
            zip(
                ["IZ", "IX", "ZI", "XI", "ZZ", "XX"],
                plt.gca().get_lines()[0].get_ydata(),
                strict=True,
            ),
        )
        assert values["ZZ"] > 0.8
        assert values["XX"] > 0.8
        assert abs(values["IZ"]) < 0.2
