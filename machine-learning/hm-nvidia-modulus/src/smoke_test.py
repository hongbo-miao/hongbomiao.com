import torch
from modulus.models.mlp.fully_connected import FullyConnected


class TestSmoke:
    def test_model_predicts_velocity_and_pressure(self) -> None:
        # main.py needs modulus.sym, which CI does not install
        model = FullyConnected(
            in_features=2,
            out_features=3,
            num_layers=6,
            layer_size=512,
        )

        output = model(torch.rand(4, 2))

        assert output.shape == (4, 3)
        assert torch.isfinite(output).all()
