"""Static backdrop: a low-frequency aurora that stays readable behind panels."""
from __future__ import annotations

import numpy as np
import torch

from ..colors import Palette
from .post import finish, low_freq_noise


def render_material(
    palette: Palette,
    *,
    seed: int,
    exposure: float = 1.0,
    bloom: float = 0.25,
    grain: float = 0.004,
    vignette: float = 0.28,
) -> tuple[np.ndarray, dict]:
    H, W = palette.shape
    device = palette.device
    with torch.no_grad():
        y = torch.linspace(0.0, 1.0, H, device=device)
        x = torch.linspace(0.0, 1.0, W, device=device)
        Y, X = torch.meshgrid(y, x, indexing="ij")

        u = 0.0125 + 0.10 * (1.0 - Y)
        # level, x, y, sigma, amplitude
        blobs = (
            (0.62, 0.18, 0.24, 0.26, 0.26),
            (0.38, 0.74, 0.62, 0.34, 0.22),
            (0.88, 0.78, 0.16, 0.16, 0.12),
            (0.18, 0.42, 0.84, 0.38, 0.16),
            (0.52, 0.52, 0.48, 0.20, 0.10),
        )
        for level, cx, cy, sigma, amp in blobs:
            g = torch.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma * sigma))
            u = u + level * g * amp
        u = u + 0.05 * low_freq_noise((H, W), seed + 3, device)
        u = u.clamp(0.0, 1.0)

        color = palette.sample(u)
        vertical = (1.02 - 0.08 * Y).unsqueeze(-1)
        img, metrics = finish(
            color * vertical,
            exposure=exposure,
            bloom_strength=bloom,
            vignette=vignette,
            grain=grain,
            seed=seed,
        )
        metrics.update({"wall_density": 0.0, "activity_mean": 0.0, "heat_mean": float(u.mean())})
    return img, metrics
