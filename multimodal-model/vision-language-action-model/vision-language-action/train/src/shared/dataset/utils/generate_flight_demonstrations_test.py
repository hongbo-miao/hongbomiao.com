import torch
from shared.dataset.utils.generate_flight_demonstrations import (
    demonstrations_to_tensors,
    generate_landing_demonstration,
    generate_takeoff_demonstration,
)


class TestGenerateFlightDemonstrations:
    def test_landing_descends_and_takeoff_climbs(self) -> None:
        images, instructions, actions = demonstrations_to_tensors(
            [generate_landing_demonstration(), generate_takeoff_demonstration()],
            torch.device("cpu"),
        )

        assert images[0].size == (256, 256)
        assert len(instructions) == 2
        assert actions[0, 2] < 0 < actions[1, 2]
