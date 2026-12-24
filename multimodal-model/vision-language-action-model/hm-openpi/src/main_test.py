import main
from openpi.policies.droid_policy import DroidInputs


class TestDroidObservation:
    def test_observation_matches_model_inputs(self) -> None:
        model_config = main.config.get_config(main.MODEL_NAME)
        droid_inputs = DroidInputs(model_type=model_config.model.model_type)

        inputs = droid_inputs(main.create_dummy_droid_observation())

        assert inputs["state"].shape == (8,)
        assert inputs["prompt"] == "pick up the object"
