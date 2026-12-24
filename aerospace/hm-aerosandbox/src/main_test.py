from functools import partialmethod

import aerosandbox as asb
import main
import pytest


class TestMain:
    def test_optimizes_glider_and_wing(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.setattr(
            asb.VortexLatticeMethod,
            "draw",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr(
            asb.Opti,
            "solve",
            partialmethod(
                asb.Opti.solve,
                max_iter=1,
                behavior_on_failure="return_last",
            ),
        )
        monkeypatch.setattr(main.p, "show_plot", lambda *_args, **_kwargs: None)

        main.main()

        assert "Alpha for max L/D" in caplog.text
