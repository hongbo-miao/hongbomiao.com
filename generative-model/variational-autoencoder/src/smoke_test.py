from pathlib import Path

import torch
from shared.services.train_variational_autoencoder import train_variational_autoencoder
from shared.services.variational_autoencoder import VAE
from shared.utils.generate_samples import generate_samples
from torch.utils.data import DataLoader, TensorDataset


class TestSmoke:
    def test_trains_and_generates_samples(self, tmp_path: Path) -> None:
        torch.manual_seed(42)
        device = torch.device("cpu")
        dataset = TensorDataset(torch.rand(4, 1, 28, 28), torch.zeros(4))
        model = VAE(hidden_dim=8, latent_dim=2)

        epoch_losses = train_variational_autoencoder(
            model=model,
            device=device,
            train_loader=DataLoader(dataset, batch_size=2),
            optimizer=torch.optim.Adam(model.parameters(), lr=0.01),
            epoch_count=5,
        )
        output_path = generate_samples(
            model=model,
            device=device,
            latent_dim=2,
            output_path=tmp_path / "samples.png",
            num_samples=4,
        )

        assert epoch_losses[-1] < epoch_losses[0]
        assert output_path.exists()
