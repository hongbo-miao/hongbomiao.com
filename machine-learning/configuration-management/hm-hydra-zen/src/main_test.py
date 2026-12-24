import main
import pytest
from hydra import compose, initialize


class TestMain:
    @pytest.mark.parametrize("model", ["small", "large"])
    def test_trains_configured_model(
        self,
        model: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        with initialize(version_base="1.3", config_path=None):
            config = compose("config", overrides=[f"model={model}", "epoch_count=1"])

        main.main(config)

        assert "Epoch 1/1" in caplog.text
        assert "Final accuracy" in caplog.text
