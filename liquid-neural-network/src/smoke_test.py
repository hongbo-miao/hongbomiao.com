import torch
from models.liquid_neural_network import LiquidNeuralNetwork
from utils.generate_sine_wave_data import generate_sine_wave_data
from utils.train_liquid_neural_network import train_liquid_neural_network


class TestSmoke:
    def test_learns_sine_wave(self) -> None:
        torch.manual_seed(42)
        inputs, targets = generate_sine_wave_data(sample_count=8, sequence_length=5)
        model = LiquidNeuralNetwork(input_size=1, hidden_size=8, output_size=1)
        initial_loss = torch.nn.functional.mse_loss(model(inputs), targets)

        train_liquid_neural_network(
            model,
            inputs,
            targets,
            epoch_count=20,
            learning_rate=0.01,
        )

        predictions = model(inputs)
        assert predictions.shape == targets.shape
        assert torch.nn.functional.mse_loss(predictions, targets) < initial_loss
