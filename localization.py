"""CUDA localization of thin vertical breaks in temporally stacked tiles."""

import torch
from torch.nn import functional as F


def normalize(values):
    lo, hi = torch.aminmax(values)
    span = hi - lo
    return torch.where(span >= 1e-8, (values - lo) / span.clamp_min(1e-8), 0.0)


def gaussian_kernel(radius, sigma, device):
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    return torch.softmax(-0.5 * (x / sigma).square(), dim=0)


def blur_profile(profile, kernel):
    radius = len(kernel) // 2
    padded = F.pad(profile[None, None], (radius, radius), mode="reflect")
    return F.conv1d(padded, kernel[None, None])[0, 0]


def smooth_grid(grid, size):
    values = F.interpolate(grid[None, None], size=size, mode="bilinear", align_corners=False)
    kernel = gaussian_kernel(5, 1.2, grid.device)
    # Reflect around the outer pixel edge, including the edge pixel itself.
    for axis in (-2, -1):
        width = values.size(axis)
        indices = torch.arange(-5, width + 5, device=grid.device)
        indices = torch.minimum(indices, 2 * width - 1 - indices)
        indices = torch.where(indices < 0, -indices - 1, indices)
        values = values.index_select(axis, indices)
        window = kernel[:, None] if axis == -2 else kernel[None, :]
        values = F.conv2d(values, window[None, None])
    return values[0, 0]


def localize(grid, rgb):
    """Combine the coarse patch response and a vertical disturbance prior."""
    coarse = smooth_grid(grid, rgb.shape[-2:])
    response = normalize(coarse)
    gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    profile = gray.mean(dim=0)
    trend = blur_profile(profile, gaussian_kernel(20, 6.5, grid.device))
    residual = (profile - trend).abs() + 0.35 * torch.gradient(profile)[0].abs()
    median = residual.quantile(0.5)
    mad = (residual - median).abs().quantile(0.5) + 1e-8
    strength = ((residual - median) / (1.4826 * mad)).clamp_min(0)
    smooth = blur_profile(strength, grid.new_tensor([1, 4, 6, 4, 1]) / 16)
    columns = normalize(response.mean(dim=0))
    peak = (normalize(smooth) * (0.05 + 0.95 * columns.square())).argmax()
    xs = torch.arange(profile.numel(), device=grid.device)
    line = torch.exp(-0.5 * ((xs - peak) / 2.0).square())
    rows = normalize(response.mean(dim=1))
    prior = normalize(line[None, :] * (0.65 + 0.35 * rows[:, None]))
    refined = normalize(0.15 * response + 0.85 * prior)
    return refined * (coarse.max() - coarse.min() + 1e-8) + coarse.min()
