from main import create_farewell_subflow, create_greeting_subflow
from prefect.logging import disable_run_logger


class TestSubflows:
    def test_greets_user(self) -> None:
        with disable_run_logger():
            assert create_greeting_subflow.fn("Rose") == "Hello Rose!"
            assert create_farewell_subflow.fn(20) == "Goodbye!"
