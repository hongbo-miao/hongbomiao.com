from pathlib import Path

import main
from kfp import compiler


class TestMain:
    def test_compiles_pipeline(self, tmp_path: Path) -> None:
        package_path = tmp_path / "pipeline.yaml"

        compiler.Compiler().compile(main.classify_fashion_mnist, str(package_path))

        pipeline = package_path.read_text()
        assert "comp-train" in pipeline
        assert "LitAutoEncoder" in pipeline
