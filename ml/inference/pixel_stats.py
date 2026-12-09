"""Per-pixel normalised reconstruction-error scoring.

Averaging squared error over a whole 256x256 image hides small defects: a scratch
covering 1% of the image barely moves the mean, while normal texture varies a lot
from pixel to pixel. Here each pixel's error is first expressed in standard
deviations of that pixel's error on defect-free training images, then the map
is smoothed and the image is scored by the mean of its highest-scoring 1% of pixels.
The same normalised map also localises the defect.

On MVTec AD "bottle" this takes the existing autoencoder from an image AUROC
of 0.50 (mean MSE) to 0.98 without retraining. See ml/evaluation/calibrate_scoring.py.
"""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_SIGMA = 4.0
DEFAULT_TOP_FRACTION = 0.01
STD_FLOOR = 1e-4


def gaussian_kernel(sigma: float) -> torch.Tensor:
    size = int(sigma * 6) | 1  # odd width covering ±3 sigma
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def gaussian_blur(maps: torch.Tensor, sigma: float = DEFAULT_SIGMA) -> torch.Tensor:
    """Blur a batch of single-channel maps shaped [N, 1, H, W]."""
    if sigma <= 0:
        return maps
    kernel = gaussian_kernel(sigma).to(maps.device, maps.dtype)
    return F.conv2d(maps, kernel, padding=kernel.shape[-1] // 2)


def squared_error_map(frames: torch.Tensor, model: nn.Module) -> torch.Tensor:
    """Per-pixel squared reconstruction error averaged over colour channels: [N, 1, H, W]."""
    with torch.no_grad():
        reconstructed = model(frames)
    return ((reconstructed - frames) ** 2).mean(dim=1, keepdim=True)


def fit_error_statistics(
    batches: Iterable[torch.Tensor],
    model: nn.Module,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-pixel mean and std of reconstruction error over defect-free images.

    Uses a streaming (sum, sum of squares) accumulation so the training set never
    has to fit in memory. Returns two tensors shaped [1, 1, H, W].
    """
    model = model.to(device).eval()
    total = total_sq = None
    count = 0
    for batch in batches:
        err = squared_error_map(batch.to(device), model).double()
        total = err.sum(0, keepdim=True) if total is None else total + err.sum(0, keepdim=True)
        total_sq = (err**2).sum(0, keepdim=True) if total_sq is None else total_sq + (err**2).sum(0, keepdim=True)
        count += err.shape[0]
    if count < 2:
        raise ValueError("At least two defect-free images are needed to fit error statistics.")
    mean = total / count
    var = (total_sq / count - mean**2).clamp_min(0) * count / (count - 1)
    return mean.float().cpu(), var.sqrt().clamp_min(STD_FLOOR).float().cpu()


def anomaly_maps(
    frames: torch.Tensor,
    model: nn.Module,
    error_mean: torch.Tensor,
    error_std: torch.Tensor,
    sigma: float = DEFAULT_SIGMA,
) -> torch.Tensor:
    """Smoothed z-score maps [N, 1, H, W]; high values mark likely defects."""
    if frames.dim() == 3:
        frames = frames.unsqueeze(0)
    device = frames.device
    err = squared_error_map(frames, model.to(device).eval())
    z = (err - error_mean.to(device)) / error_std.to(device)
    return gaussian_blur(z, sigma)


def top_fraction_score(maps: torch.Tensor, top_fraction: float = DEFAULT_TOP_FRACTION) -> list[float]:
    """Mean of the highest ``top_fraction`` of pixels in each map."""
    flat = maps.flatten(start_dim=1)
    k = max(1, int(flat.shape[1] * top_fraction))
    return flat.topk(k, dim=1).values.mean(dim=1).cpu().tolist()


def normalized_scores(
    frames: torch.Tensor,
    model: nn.Module,
    error_mean: torch.Tensor,
    error_std: torch.Tensor,
    sigma: float = DEFAULT_SIGMA,
    top_fraction: float = DEFAULT_TOP_FRACTION,
) -> list[float]:
    return top_fraction_score(anomaly_maps(frames, model, error_mean, error_std, sigma), top_fraction)
