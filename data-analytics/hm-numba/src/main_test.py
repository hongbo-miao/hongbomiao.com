from main import sum_of_squares_cpu_numba, sum_of_squares_python


class TestSumOfSquares:
    def test_numba_matches_python(self) -> None:
        assert sum_of_squares_cpu_numba(100) == sum_of_squares_python(100) == 328350
