from pathlib import Path

import h5py
import numpy as np
from main import Hdf5Util


class TestHdf5Util:
    def test_reads_two_dimensional_datasets(self, tmp_path: Path) -> None:
        hdf5_path = tmp_path / "data.h5"
        with h5py.File(hdf5_path, "w") as file:
            file["group/matrix"] = np.array([[1, 2], [3, 4]])
            file["vector"] = np.array([1, 2])

        dfs = Hdf5Util.process_file(hdf5_path)

        assert list(dfs) == ["group/matrix"]
        assert dfs["group/matrix"].rows() == [(1, 2), (3, 4)]
