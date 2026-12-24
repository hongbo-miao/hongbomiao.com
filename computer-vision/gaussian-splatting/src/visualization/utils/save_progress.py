from pathlib import Path

import matplotlib.pyplot as plt
import torch


def save_progress(snapshots: dict[int, torch.Tensor], output_path: Path) -> None:
    """Save renders of one view taken at different training steps."""
    figure, axes = plt.subplots(
        1,
        len(snapshots),
        figsize=(3 * len(snapshots), 3.3),
        squeeze=False,
    )
    for axis, (step, image) in zip(axes[0], snapshots.items(), strict=True):
        axis.imshow(image.clamp(0, 1).cpu().numpy())
        axis.set_axis_off()
        axis.set_title(f"Step {step}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
