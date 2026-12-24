from unittest.mock import MagicMock

import genesis as gs
import main
import pytest


class TestMain:
    def test_controls_robot_arm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        init = gs.init
        create_scene = gs.Scene
        scene = MagicMock()

        # Validate the real scene options, but skip the slow physics compilation
        def create_mock_scene(**options: object) -> MagicMock:
            create_scene(**{**options, "show_viewer": False})
            return scene

        monkeypatch.setattr(gs, "init", lambda **_: init(backend=gs.cpu))
        monkeypatch.setattr(gs, "Scene", create_mock_scene)

        main.main()

        robot_arm = scene.add_entity.return_value
        scene.build.assert_called_once_with()
        assert scene.step.call_count == 150 + 1250
        assert robot_arm.control_dofs_position.called
        assert robot_arm.control_dofs_velocity.called
