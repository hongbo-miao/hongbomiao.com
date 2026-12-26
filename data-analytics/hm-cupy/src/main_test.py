from main import sum_of_squares_numpy


class TestSumOfSquares:
    def test_numpy(self) -> None:
        assert sum_of_squares_numpy(4) == 14
