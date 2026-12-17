import pytest
from shared.services.environment_server import get_task_dir


class TestGetTaskDir:
    def test_resolves_bundled_task(self) -> None:
        task_dir = get_task_dir("libero-style/libero-cube-on-plate")
        assert (task_dir / "task.md").is_file()

    def test_rejects_unknown_task(self) -> None:
        with pytest.raises(ValueError, match="Unknown RoboUse task"):
            get_task_dir("libero-style/does-not-exist")
