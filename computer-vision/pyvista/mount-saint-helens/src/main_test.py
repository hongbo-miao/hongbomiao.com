from unittest.mock import Mock

import main
import numpy as np
import pytest
import pyvista as pv


class TestMain:
    def test_shows_warped_terrain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        terrain = pv.ImageData(dimensions=(4, 4, 1))
        terrain["height"] = np.arange(16.0)
        plotter = Mock(spec=pv.Plotter)
        monkeypatch.setattr(
            pv.examples,
            "download_st_helens",
            lambda: terrain,
        )
        monkeypatch.setattr(pv, "Plotter", lambda: plotter)

        main.main()

        mesh = plotter.add_mesh.call_args.args[0]
        assert mesh.points[:, 2].tolist() == list(range(16))
        plotter.show.assert_called_once()
