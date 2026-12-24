import re

import main
import pytest


class TestMain:
    def test_classifies_iris(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level("INFO")

        main.main()

        accuracy = re.search(r"Accuracy: ([\d.]+)", caplog.text)
        assert accuracy
        assert float(accuracy[1]) > 0.9
