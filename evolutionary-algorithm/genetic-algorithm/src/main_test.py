import re

import main
import pytest


class TestMain:
    def test_decodes_chromosome_range(self) -> None:
        assert main.decode_chromosome_to_value("0" * 16) == main.X_MIN
        assert main.decode_chromosome_to_value("1" * 16) == main.X_MAX

    def test_finds_near_optimal_solution(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")

        main.main()

        fitness_values = re.findall(r"f\(x\) = ([\d.]+)", caplog.text)
        assert len(fitness_values) == main.GENERATION_COUNT
        assert float(fitness_values[-1]) > 1.6
