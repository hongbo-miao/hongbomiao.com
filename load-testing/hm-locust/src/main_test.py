import importlib
from unittest.mock import MagicMock

import pytest
from locust.env import Environment


class TestMain:
    def test_signs_in_before_tasks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SEED_USER_PASSWORD", "test")
        main = importlib.import_module("main")
        monkeypatch.setattr(main.WebsiteUser, "host", "http://localhost")
        user = main.WebsiteUser(Environment())
        user.client = MagicMock()
        user.client.post.return_value.content = (
            '{"data": {"signIn": {"jwtToken": "test-token"}}}'
        )

        user.on_start()

        assert user.client.post.call_args.args == ("/graphql",)
        assert user.jwt_token == "test-token"  # noqa: S105
