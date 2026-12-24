from pathlib import Path

import matplotlib.pyplot as plt
import torch


def save_comparison(
    targets: list[torch.Tensor],
    images: list[torch.Tensor],
    output_path: Path,
) -> None:
    """Save real images in the top row and rendered images in the bottom row."""
    figure, axes = plt.subplots(
        2,
        len(images),
        figsize=(3 * len(images), 6.4),
        squeeze=False,
    )
    for row, (label, row_images) in enumerate(
        [("Ground truth", targets), ("3DGS render", images)],
    ):
        for column, image in enumerate(row_images):
            axes[row, column].imshow(image.clamp(0, 1).cpu().numpy())
            axes[row, column].set_axis_off()
            axes[row, column].set_title(f"{label}, new view {column + 1}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
