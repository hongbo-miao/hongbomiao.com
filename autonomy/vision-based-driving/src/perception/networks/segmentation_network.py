import torch
from perception.types.semantic_class import SemanticClass
from torch import nn


def create_convolution_block(input_channels: int, output_channels: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
    )


class SegmentationNetwork(nn.Module):
    """A small U-Net. The way down finds what is in the image, the way up finds where."""

    def __init__(self, channels: tuple[int, ...] = (16, 32, 64, 96)) -> None:
        super().__init__()
        self.encoders = nn.ModuleList(
            create_convolution_block(input_channels, output_channels)
            for input_channels, output_channels in zip(
                (3, *channels[:-1]),
                channels,
                strict=True,
            )
        )
        self.decoders = nn.ModuleList(
            create_convolution_block(low_channels + high_channels, high_channels)
            for low_channels, high_channels in zip(
                channels[:0:-1],
                channels[-2::-1],
                strict=True,
            )
        )
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.head = nn.Conv2d(channels[0], len(SemanticClass), 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Take images in [0, 1] with shape (batch, 3, height, width) and return logits."""
        features = images - 0.5
        skipped_features = []
        for index, encoder in enumerate(self.encoders):
            features = encoder(features if index == 0 else self.pool(features))
            skipped_features.append(features)
        skipped_features.pop()
        for decoder in self.decoders:
            features = torch.cat(
                [self.upsample(features), skipped_features.pop()],
                dim=1,
            )
            features = decoder(features)
        return self.head(features)
