from pathlib import Path

import pytest
import yaml
from axolotl.utils.schemas.config import AxolotlInputConfig

CONFIG_PATHS = sorted((Path(__file__).parents[1] / "config").rglob("*.yaml"))


class TestSmoke:
    @pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda path: path.stem)
    def test_config_is_valid(self, path: Path) -> None:
        config = AxolotlInputConfig(**yaml.safe_load(path.read_text()))

        assert config.adapter in {"lora", "qlora"}
