from pathlib import Path

import main
from kfp import compiler


class TestMain:
    def test_components(self) -> None:
        assert main.add.python_func(1, 2) == 3
        assert main.multiply.python_func(3, 10) == 30

    def test_compiles_pipeline(self, tmp_path: Path) -> None:
        package_path = tmp_path / "pipeline.yaml"

        compiler.Compiler().compile(main.calculate, str(package_path))

        assert "comp-multiply" in package_path.read_text()
