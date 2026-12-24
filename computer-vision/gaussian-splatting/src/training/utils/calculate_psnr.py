import torch


@torch.no_grad()
def calculate_psnr(image: torch.Tensor, target: torch.Tensor) -> float:
    """Get the peak signal-to-noise ratio in dB. Higher is better."""
    mean_squared_error = (image.clamp(0, 1) - target).square().mean()
    return (-10 * torch.log10(mean_squared_error)).item()
