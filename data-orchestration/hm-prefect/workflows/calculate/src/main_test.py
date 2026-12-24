import main
import pytest


class TestTasks:
    def test_calculates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(main.time, "sleep", lambda _seconds: None)

        assert main.expand.fn(3) == [0, 1, 2]
        assert main.power.fn(3, 2) == 9
        assert main.multiply.fn(9, 100) == 900
        assert main.add.fn(900, 9) == 909
        assert main.sum_up.fn([1, 2, 3]) == 6
