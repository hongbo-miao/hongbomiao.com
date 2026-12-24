import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames
from sunpy.map import make_fitswcs_header


class TestMain:
    def test_counts_bright_regions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = np.ones((200, 200))
        data[40:70, 40:70] = 10_000
        data[130:160, 130:160] = 10_000
        center = SkyCoord(
            0 * u.arcsec,
            0 * u.arcsec,
            obstime="2024-01-01",
            observer="earth",
            frame=frames.Helioprojective,
        )
        header = make_fitswcs_header(data, center, scale=[10, 10] * u.arcsec / u.pixel)
        sample = SimpleNamespace(AIA_193_IMAGE=(data, header))
        monkeypatch.setitem(sys.modules, "sunpy.data.sample", sample)
        monkeypatch.setattr(plt, "show", Mock())

        importlib.import_module("main").main()

        [text] = plt.gcf().texts
        assert text.get_text() == "Number of bright regions = 2"
