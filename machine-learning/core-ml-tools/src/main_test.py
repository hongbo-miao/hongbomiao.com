from pathlib import Path

import main
import pytest
from coremltools.models import datatypes, utils
from coremltools.models.neural_network import NeuralNetworkBuilder


class TestMain:
    def test_logs_model_inputs_and_outputs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        monkeypatch.chdir(tmp_path)
        builder = NeuralNetworkBuilder(
            [("image", datatypes.Array(3))],
            [("score", datatypes.Array(3))],
        )
        builder.add_activation("relu", "RELU", "image", "score")
        Path("data").mkdir()
        utils.save_spec(builder.spec, "data/model.mlmodel")

        main.main()

        assert "image: multiArrayType shape=[3]" in caplog.text
        assert "score: multiArrayType shape=[3]" in caplog.text
