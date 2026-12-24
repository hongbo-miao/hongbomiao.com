from unittest.mock import Mock

import main
import pytest


class TestMain:
    def test_appends_data_points(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dataframe = Mock()
        monkeypatch.setattr(main.st, "dataframe", dataframe)
        monkeypatch.setattr(
            main,
            "time",
            Mock(sleep=Mock(side_effect=[None, KeyboardInterrupt])),
        )

        with pytest.raises(KeyboardInterrupt):
            main.main()

        assert [call.args[0].shape for call in dataframe.call_args_list] == [
            (1, 3),
            (2, 3),
        ]
