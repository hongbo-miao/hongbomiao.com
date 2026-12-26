from pathlib import Path

from streamlit.testing.v1 import AppTest


class TestMain:
    def test_renders_map(self) -> None:
        app = AppTest.from_file(Path(__file__).with_name("main.py")).run(timeout=30)

        assert not app.exception
        assert app.title[0].value == "Map"
        assert app.get("deck_gl_json_chart")
