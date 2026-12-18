import dagster as dg
from definitions import defs


class TestDefinitions:
    def test_load(self) -> None:
        dg.Definitions.validate_loadable(defs)
