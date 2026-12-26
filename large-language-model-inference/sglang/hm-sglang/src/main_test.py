import main
import pytest
from sglang.lang.backend.base_backend import BaseBackend


class FakeBackend(BaseBackend):
    def generate(self, *_: object, **__: object) -> tuple[str, dict]:
        return "Gravity is a force.", {}


class TestGetAnswer:
    def test_returns_generated_answer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(main.sgl, "RuntimeEndpoint", lambda _url: FakeBackend())

        assert main.get_answer("What is gravity?") == "Gravity is a force."
