import pytest
from conftest import TOY_DRONE_ID
from experiments import Experiment, Fetch, get_experiment, new_experiment_id
from pydantic import ValidationError


class TestExperiment:
    def test_columns_and_dictionary_follow_the_config(self) -> None:
        experiment = get_experiment(TOY_DRONE_ID)
        assert experiment.columns() == ["altitude_m", "thrust_pct", "cmd_altitude_m"]
        dictionary = experiment.signal_dictionary().to_pylist()
        command = next(row for row in dictionary if row["column"] == "cmd_altitude_m")
        assert command["source_path"] == "action"
        assert command["experiment_id"] == TOY_DRONE_ID
        assert command["quantity"] == "position"

    def test_unknown_signal_is_rejected(self) -> None:
        config = get_experiment(TOY_DRONE_ID).model_dump()
        config["comparison"]["signals"] = ["no_such_signal"]
        with pytest.raises(ValidationError, match="unknown signals"):
            Experiment.model_validate(config)

    def test_huggingface_fetch_needs_a_pinned_revision(self) -> None:
        config = get_experiment(TOY_DRONE_ID).model_dump()
        config["sources"][0]["fetch"] = {"kind": "huggingface", "repository": "a/b"}
        with pytest.raises(ValidationError, match="pinned revision"):
            Experiment.model_validate(config)


class TestIdentity:
    def test_found_by_id_or_name(self) -> None:
        assert get_experiment("toy-drone").id == TOY_DRONE_ID
        assert get_experiment(TOY_DRONE_ID).name == "toy-drone"

    def test_id_must_be_a_uuid7(self) -> None:
        config = get_experiment(TOY_DRONE_ID).model_dump()
        config["id"] = "toy-drone"
        with pytest.raises(ValidationError, match="id"):
            Experiment.model_validate(config)
        config["id"] = new_experiment_id()
        assert Experiment.model_validate(config).id == config["id"]


class TestRawKey:
    def test_same_data_shares_one_folder_across_experiments(self) -> None:
        def fetch(patterns: list[str] | None = None) -> Fetch:
            return Fetch(
                kind="huggingface",
                repository="org/data",
                revision="abc",
                allow_patterns=patterns,
            )

        assert fetch().raw_key == "huggingface/org/data/abc"
        assert fetch(["real/*", "sim/*"]).raw_key == fetch(["sim/*", "real/*"]).raw_key
        assert fetch(["real/*"]).raw_key != fetch(["sim/*"]).raw_key

    def test_uploads_and_object_store(self) -> None:
        upload = Fetch(kind="store", path="uploads/field", version="v2")
        assert upload.raw_key == "uploads/field/v2"
        copied = Fetch(kind="object_store", uri="s3://other/runs/", version="2026-12")
        assert copied.raw_key == "object_store/other/runs/2026-12"
