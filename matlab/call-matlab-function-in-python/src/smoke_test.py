import matlab.engine


class TestMatlabEngine:
    def test_engine_loads(self) -> None:
        assert matlab.engine.find_matlab() == ()
