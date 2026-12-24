import main
import openmdao.api as om
import pytest


class TestMain:
    def test_optimizes_wing_to_target_lift(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        problems: list[om.Problem] = []
        monkeypatch.setattr(main, "n2", problems.append)

        main.main()

        lift_coefficient = problems[0].get_val("aero_point_0.wing_perf.CL")
        assert lift_coefficient[0] == pytest.approx(0.5, abs=1e-3)
