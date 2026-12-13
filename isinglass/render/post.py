"""Post-processing: bloom, tone mapping, vignette, grain and dithering.

The renderer works in linear light and only converts to sRGB at the very end.
That is what makes the glow read as light instead of as a coloured blur.
"""
from __future__ import annotations

import torch

from ..filters import gaussian_blur, smoothstep


def aces(x: torch.Tensor) -> torch.Tensor:
    """Narkowicz ACES fitted curve; accepts HDR values above one."""
    x = x.clamp(min=0.0)
    return ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.pow(1.0 / 2.4) - 0.055)


def bloom(hdr: torch.Tensor, strength: float, threshold: float = 0.42) -> torch.Tensor:
    """Multi-scale HDR bloom from a bright-pass."""
    if strength <= 0:
        return torch.zeros_like(hdr)
    bright = (hdr - threshold).clamp(min=0.0)
    levels = ((2.0, 0.50), (6.0, 0.30), (14.0, 0.16), (28.0, 0.08))
    acc = torch.zeros_like(hdr)
    for sigma, weight in levels:
        b = torch.stack(
            [gaussian_blur(bright[..., c], sigma) for c in range(bright.shape[-1])],
            dim=-1,
        )
        acc = acc + b * weight
    return acc * strength


def vignette_field(shape: tuple[int, int], strength: float, device: torch.device) -> torch.Tensor:
    H, W = shape
    x = torch.linspace(-1.0, 1.0, W, device=device)
    y = torch.linspace(-1.0, 1.0, H, device=device)
    Y, X = torch.meshgrid(y, x, indexing="ij")
    r = torch.sqrt((X * 1.05) ** 2 + (Y * 0.80) ** 2)
    return (1.0 - strength * smoothstep(0.35, 1.35, r) ** 1.7).clamp(0.0, 1.0)


def low_freq_noise(
    shape: tuple[int, int], seed: int, device: torch.device, scale: int = 18
) -> torch.Tensor:
    """Deterministic low-frequency field in [0, 1], centred on 0.5.

    Generated small and upsampled.
    """
    H, W = shape
    gh = max(2, H // scale)
    gw = max(2, W // scale)
    gen = torch.Generator().manual_seed(seed + 17)
    small = torch.randn((gh, gw), generator=gen, dtype=torch.float32).to(device)
    small = gaussian_blur(small, 2.4)
    up = torch.nn.functional.interpolate(
        small.view(1, 1, gh, gw), size=(H, W), mode="bilinear", align_corners=False
    ).view(H, W)
    # The field is signed: scale by a robust amplitude and shift, so that the
    # negative half is kept instead of being clipped to a flat zero.
    amplitude = torch.quantile(up.abs().flatten(), 0.995).clamp(min=1e-8)
    return (0.5 + 0.5 * up / amplitude).clamp(0.0, 1.0)


def add_grain(
    img: torch.Tensor, seed: int, amount: float, device: torch.device
) -> torch.Tensor:
    """Luminance-dependent monochrome grain, stronger in the mid-tones."""
    if amount <= 0:
        return img
    H, W = img.shape[:2]
    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    amp = amount * (0.35 + 1.8 * luma * (1.0 - luma))
    gen = torch.Generator().manual_seed(seed + 991)
    noise = torch.randn((H, W, 1), generator=gen, dtype=torch.float32).to(device)
    return img + noise * amp.unsqueeze(-1)


def add_dither(
    img: torch.Tensor, seed: int, device: torch.device, amount: float = 0.5
) -> torch.Tensor:
    """Sub-LSB dither to kill banding in dark gradients."""
    H, W = img.shape[:2]
    gen = torch.Generator().manual_seed(seed + 313)
    noise = torch.rand((H, W, 1), generator=gen, dtype=torch.float32).to(device)
    return img + (noise - 0.5) * (amount / 255.0)


def finish(
    hdr: torch.Tensor,
    *,
    exposure: float,
    bloom_strength: float,
    bloom_threshold: float = 0.42,
    vignette: float,
    grain: float,
    seed: int,
    dither: bool = True,
) -> tuple[torch.Tensor, dict]:
    """HDR linear → sRGB uint8 image plus a small metrics dictionary."""
    H, W = hdr.shape[:2]
    device = hdr.device
    x = hdr * exposure
    x = x + bloom(x, bloom_strength, bloom_threshold)
    x = x * vignette_field((H, W), vignette, device).unsqueeze(-1)
    x = aces(x)
    img = linear_to_srgb(x)

    # Teal-and-orange grade: cool the shadows so the ember accents read as
    # light rather than as brown paint.
    luma0 = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    cool = torch.tensor([0.0, 0.022, 0.050], dtype=torch.float32, device=device)
    img = img + cool * ((1.0 - luma0).clamp(0.0, 1.0) ** 2).unsqueeze(-1)

    img = add_grain(img, seed, grain, device)
    if dither:
        img = add_dither(img, seed, device)
    img = img.clamp(0.0, 1.0)

    luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
    sample = luma.flatten()[::7]
    metrics = {
        "L_mean": float(luma.mean()),
        "L_p05": float(torch.quantile(sample, 0.05)),
        "L_p95": float(torch.quantile(sample, 0.95)),
        "clipped_high": float((luma >= 0.998).float().mean()),
        "clipped_low": float((luma <= 0.002).float().mean()),
    }
    out = (img * 255.0).round().to(torch.uint8).cpu().numpy()
    return out, metrics
