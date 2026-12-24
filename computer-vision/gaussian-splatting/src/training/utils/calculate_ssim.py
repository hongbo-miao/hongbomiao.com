import torch

WINDOW_SIZE = 11
WINDOW_SIGMA = 1.5
C1 = 0.01**2
C2 = 0.03**2


def calculate_ssim(image: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compare local brightness, contrast and structure. Identical images score 1."""
    offsets = torch.arange(WINDOW_SIZE, device=image.device) - WINDOW_SIZE // 2
    window_1d = torch.exp(-(offsets**2) / (2 * WINDOW_SIGMA**2))
    window_1d = window_1d / window_1d.sum()
    window = torch.outer(window_1d, window_1d).expand(3, 1, -1, -1)

    def blur(values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.conv2d(
            values,
            window,
            padding=WINDOW_SIZE // 2,
            groups=3,
        )

    a = image.permute(2, 0, 1)[None]
    b = target.permute(2, 0, 1)[None]
    mean_a = blur(a)
    mean_b = blur(b)
    variance_a = blur(a * a) - mean_a**2
    variance_b = blur(b * b) - mean_b**2
    covariance = blur(a * b) - mean_a * mean_b
    ssim = ((2 * mean_a * mean_b + C1) * (2 * covariance + C2)) / (
        (mean_a**2 + mean_b**2 + C1) * (variance_a + variance_b + C2)
    )
    return ssim.mean()
