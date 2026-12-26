import main


class TestCountPrimes:
    def test_taichi_matches_python(self) -> None:
        assert main.count_primes_python(100) == 25
        assert main.count_primes_taichi(100) == 25
