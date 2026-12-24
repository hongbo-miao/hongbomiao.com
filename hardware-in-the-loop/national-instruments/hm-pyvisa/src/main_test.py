from unittest.mock import create_autospec

import main
import pytest
import pyvisa


class TestMain:
    def test_opens_and_closes_instrument(self, monkeypatch: pytest.MonkeyPatch) -> None:
        resource_manager = create_autospec(pyvisa.ResourceManager, instance=True)
        monkeypatch.setattr(main.pyvisa, "ResourceManager", lambda: resource_manager)

        main.main()

        resource_manager.open_resource.assert_called_once_with("ASRL1::INSTR")
        resource_manager.open_resource.return_value.close.assert_called_once_with()
