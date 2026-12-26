import importlib
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import sklearn.ensemble
import sklearn.preprocessing


class HostArray(np.ndarray):
    @property
    def values_host(self) -> np.ndarray:
        return np.asarray(self)


def to_host_array(values: np.ndarray) -> HostArray:
    return np.asarray(values).view(HostArray)


class RandomForestClassifier(sklearn.ensemble.RandomForestClassifier):
    def predict(self, x: np.ndarray) -> HostArray:
        return to_host_array(super().predict(x))


class TestMain:
    def test_classifies_iris_without_gpu(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        cudf = SimpleNamespace(DataFrame=to_host_array, Series=to_host_array)
        ensemble = SimpleNamespace(RandomForestClassifier=RandomForestClassifier)
        with monkeypatch.context() as context:
            context.setitem(sys.modules, "cudf", cudf)
            context.setitem(sys.modules, "cuml", SimpleNamespace())
            context.setitem(sys.modules, "cuml.ensemble", ensemble)
            context.setitem(sys.modules, "cuml.preprocessing", sklearn.preprocessing)
            main = importlib.import_module("main")

        main.main()

        accuracy = re.search(r"Accuracy: ([\d.]+)", caplog.text)
        assert accuracy
        assert float(accuracy[1]) > 0.9
