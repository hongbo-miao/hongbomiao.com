import torch
from models.flow_matching_model import FlowMatchingModel
from torch import nn
from utils.generate_samples import generate_samples
from utils.generate_two_moons_data import generate_two_moons_data
from utils.train_flow_matching import train_flow_matching


class TestSmoke:
    def test_trains_and_generates_samples(self) -> None:
        model = FlowMatchingModel(input_dimension=2, hidden_dimension=8)
        initial_weight = model.network[0].weight.clone()

        train_flow_matching(
            model=model,
            target_data=generate_two_moons_data(sample_count=20),
            optimizer=torch.optim.Adam(model.parameters()),
            loss_function=nn.MSELoss(),
            epoch_count=2,
            batch_size=4,
        )
        samples = generate_samples(
            model=model,
            sample_count=5,
            time_step_count=3,
            device=torch.device("cpu"),
        )

        assert not torch.equal(model.network[0].weight, initial_weight)
        assert samples.shape == (5, 2)
        assert samples.isfinite().all()
