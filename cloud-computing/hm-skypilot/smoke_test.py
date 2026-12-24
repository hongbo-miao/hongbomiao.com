from pathlib import Path

import pytest
import sky

TASK_PATHS = sorted(Path("workspaces").glob("*/experiment.sky.yaml"))


class TestSmoke:
    @pytest.mark.parametrize("path", TASK_PATHS, ids=lambda path: path.parent.name)
    def test_task_config_is_valid(self, path: Path) -> None:
        task = sky.Task.from_yaml(str(path))

        assert task.name == "experiment-task"
        assert task.resources
