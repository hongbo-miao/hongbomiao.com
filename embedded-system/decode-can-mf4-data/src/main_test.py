from pathlib import Path

import numpy as np
from asammdf import MDF, Signal
from main import Mf4Util


class TestMf4Util:
    def test_reads_signals(self, tmp_path: Path) -> None:
        mf4_path = tmp_path / "can.mf4"
        voltage = Signal(
            samples=np.array([48.0, 48.5]),
            timestamps=np.array([0.0, 1.0]),
            name="Voltage",
        )
        with MDF() as mdf:
            mdf.append(voltage)
            mdf.save(mf4_path)

        df = Mf4Util.process_file(mf4_path)

        assert df["Voltage"].to_list() == [48.0, 48.5]
