from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from main import main


def test_kriging_predictions() -> None:
    with patch.object(plt, "show") as show:
        try:
            main()
            show.assert_called_once_with()
            predictions = plt.gca().lines[1].get_ydata()
            assert len(predictions) == 100
            assert np.isfinite(predictions).all()
        finally:
            plt.close("all")
