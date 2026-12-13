"""The signature texture: domain walls as molten glass, not as a filter.

Pipeline per frame
    spin lattice → isolated-spin cleanup → signed distance to the wall →
    anti-aliased wall/profile fields → scalar "heat" field → OKLab ramp →
    directional shading + ambient occlusion → linear HDR → bloom → ACES → sRGB.

Every field is computed at output resolution, so walls keep a constant width in
screen pixels regardless of the simulation lattice.
"""
from __future__ import annotations

import numpy as np
import torch

from ..colors import Palette
from ..filters import boundary, gaussian_blur, normalized, resize, smoothstep, sobel
from .post import finish, low_freq_noise


def _prepare(s: torch.Tensor, activity: torch.Tensor, size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    if (s.shape[0], s.shape[1]) != size:
        s = resize(s, size, mode="bilinear")
        activity = resize(activity, size, mode="bilinear")
    return s, activity


def render_texture(
    s: torch.Tensor,
    activity: torch.Tensor,
    palette: Palette,
    *,
    seed: int,
    exposure: float = 1.0,
    bloom: float = 0.45,
    wall_width: float = 1.1,
    grain: float = 0.006,
    vignette: float = 0.32,
    focus_center: tuple[float, float] = (0.5, 0.5),
    focus_radius: float = 0.2,
    focus_strength: float = 0.0,
    dither: bool = True,
    clean: bool = True,
) -> tuple[np.ndarray, dict]:
    """Render a spin configuration as an Isinglass frame.

    Returns ``(uint8 RGB image, metrics)``.  ``metrics`` is stored in the run
    metadata and used by the seed-scan scorer.
    """
    H, W = palette.shape
    device = s.device
    with torch.no_grad():
        s, activity = _prepare(s, activity, (H, W))

        # Kill one-spin islands without touching the domain walls: a 3x3 blur
        # of a bulk spin stays ±1, a wall cell stays on its side, an isolated
        # spin flips because its neighbours dominate.
        if clean:
            s_clean = torch.sign(gaussian_blur(s, 1.35) + 0.025 * s)
            sb = gaussian_blur(s_clean, 0.9)
        else:
            s_clean = s
            sb = gaussian_blur(s_clean, 1.7)

        gx, gy = sobel(sb)
        grad = torch.sqrt(gx * gx + gy * gy) + 1e-6
        wobble = (low_freq_noise((H, W), seed + 13, device, scale=3) - 0.5) * (1.8 if clean else 6.0)
        dist = sb / grad + wobble  # approximate signed distance to the wall

        width = max(float(wall_width), 0.35)
        wall = torch.exp(-0.5 * (dist / width) ** 2)
        wall = smoothstep(0.18, 0.72, wall)
        core = torch.exp(-0.5 * (dist / (width * 0.42)) ** 2)

        glow = gaussian_blur(wall, 8.0)
        glow = normalized(glow, 0.995)

        b = boundary(s_clean > 0)
        junction = (b >= 3).float()
        junction = normalized(gaussian_blur(junction, 2.2), 0.995)

        if float(activity.max()) > 0:
            act = normalized(activity, 0.995)
            act = normalized(gaussian_blur(act, 20.0), 0.99)
            act = smoothstep(0.05, 0.80, act)
        else:
            act = torch.zeros((H, W), device=device)

        mist = low_freq_noise((H, W), seed, device)
        fine = low_freq_noise((H, W), seed + 5, device, scale=7)
        fine2 = low_freq_noise((H, W), seed + 7, device, scale=4)
        spark = low_freq_noise((H, W), seed + 9, device, scale=10)
        orientation = gaussian_blur(s_clean, 8.0).clamp(-1.0, 1.0)
        up_share = 0.5 * (1.0 + orientation)

        # Two-tone base: cold obsidian where the spins point down, a warm
        # ember plateau where they point up.  The Gaussian focus mask keeps the
        # warmth concentrated on the focal domain, so the subject reads.
        xx = torch.linspace(0.0, 1.0, W, device=device).view(1, W)
        yy = torch.linspace(0.0, 1.0, H, device=device).view(H, 1)
        if focus_strength > 0:
            cx, cy = focus_center
            fr = max(float(focus_radius), 0.02)
            fd = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            focal = 1.0 - smoothstep(0.85 * fr, 1.55 * fr, fd)
        else:
            focal = torch.zeros((H, W), device=device)
        warm_mix = (up_share * focal).clamp(0.0, 1.0)
        cold = palette.sample(0.034 + 0.045 * mist + 0.030 * fine)
        warm = palette.sample(0.331 + 0.120 * focal + 0.080 * mist + 0.060 * fine)
        cold = cold * (0.83 + 0.20 * fine2).unsqueeze(-1)
        warm = warm * (0.56 + 0.52 * fine2).unsqueeze(-1)
        base = cold * (1.0 - warm_mix).unsqueeze(-1) + warm * warm_mix.unsqueeze(-1)

        heat = (
            0.620 * wall
            + 0.300 * core
            + 0.160 * junction
            + 0.050 * act
            + 0.080 * glow
        ).clamp(0.0, 1.0)
        heat = (heat * (0.63 + 0.44 * spark)).clamp(0.0, 1.0) ** 1.45
        wall_color = palette.sample(0.760 + 0.160 * core + 0.100 * junction + 0.040 * act)
        color = base * (1.0 - heat).unsqueeze(-1) + wall_color * heat.unsqueeze(-1)

        # Terrain shading: the spin field is a height map. Domain interiors are
        # plateaus, walls are cliffs; a low-frequency mist gives the plateaus
        # gentle undulation so they do not read as flat fill.
        height = sb + 0.22 * (mist * 2.0 - 1.0) + 0.04 * orientation
        hx, hy = sobel(height)
        k = 2.6
        nx, ny, nz = -hx * k, -hy * k, torch.ones_like(hx)
        norm = torch.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        lx, ly, lz = -0.55, 0.35, 0.76
        diff = (nx * lx + ny * ly + nz * lz) / norm
        diff = diff.clamp(0.0, 1.0)
        shade = 0.55 + 0.62 * diff

        # Blinn-Phong highlight on the cliff crests.
        hx2, hy2, hz2 = lx, ly, lz + 1.0
        hn = (hx2 * hx2 + hy2 * hy2 + hz2 * hz2) ** 0.5
        ndoth = (nx * hx2 + ny * hy2 + nz * hz2) / (norm * hn)
        spec = ndoth.clamp(min=0.0).pow(38.0)

        # Faint occlusion where walls cluster, so the texture has depth.
        density = normalized(gaussian_blur(wall, 18.0), 0.995)
        ao = 1.0 - 0.22 * density

        y = torch.linspace(0.0, 1.0, H, device=device).view(H, 1)
        vertical = 1.08 - 0.20 * y

        hdr = color * (shade * ao * vertical).unsqueeze(-1)
        hdr = hdr + palette.color_at(1.0) * spec.unsqueeze(-1) * 0.30
        halo = normalized(gaussian_blur(wall, 16.0), 0.995)
        hdr = hdr + palette.color_at(0.72) * halo.unsqueeze(-1) * 0.06

        img, metrics = finish(
            hdr,
            exposure=exposure,
            bloom_strength=bloom,
            bloom_threshold=0.45,
            vignette=vignette,
            grain=grain,
            seed=seed,
            dither=dither,
        )
        metrics.update(
            {
                "wall_density": float((wall > 0.5).float().mean()),
                "activity_mean": float(act.mean()),
                "heat_mean": float(heat.mean()),
            }
        )
    return img, metrics
