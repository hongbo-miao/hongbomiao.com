from main import app


class TestMain:
    def test_runs_notebook(self) -> None:
        _, definitions = app.run()

        assert definitions["num"] == 42
        assert definitions["icon"].value == "🍃"
