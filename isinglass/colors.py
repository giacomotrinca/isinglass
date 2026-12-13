"""Colour themes, perceptual ramps and spatial blending.

Themes live in ``colors.toml``.  A theme is a set of semantic roles plus an
optional ``ramp``: an ordered list of sRGB stops used to map a scalar field
(darkness → incandescent core) to colour.  Ramps are interpolated in OKLab, so
mid-tones stay clean instead of turning muddy.

``resolve_palette`` returns a :class:`Palette`: a small per-pixel sampler that
maps any scalar field in ``[0, 1]`` to linear-light RGB, blending two themes
where needed.
"""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ._paths import data_dir

COLORS_FILE = data_dir() / "colors.toml"

MIX_MODES = ("clouds", "gradient", "radial", "angular", "zones")
ROLES = ("background", "surface_dim", "accent", "accent_dim", "accent_hi")
LUT_SIZE = 1024


# --------------------------------------------------------------------------- #
# sRGB ↔ linear ↔ OKLab
# --------------------------------------------------------------------------- #
def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Linear-light RGB (…, 3) → OKLab."""
    lms = np.asarray(rgb, dtype=np.float64) @ _M1.T
    lms = np.cbrt(np.maximum(lms, 0.0))
    return lms @ _M2.T


def oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """OKLab → linear-light RGB (…, 3), clipped to [0, 1]."""
    lms = np.asarray(lab, dtype=np.float64) @ _M2_INV.T
    rgb = (lms ** 3) @ _M1_INV.T
    return np.clip(rgb, 0.0, 1.0)


def _hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.strip().lstrip("#")
    if len(h) != 6:
        raise ValueError(f"invalid hex colour: {h!r}")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _rgb01(rgb: tuple[int, int, int]) -> np.ndarray:
    return np.asarray(rgb, dtype=np.float64) / 255.0


def mix_srgb(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    """Perceptual mix of two sRGB colours."""
    lab = rgb_to_oklab(_srgb_to_linear(_rgb01(a))) * (1.0 - t) + rgb_to_oklab(
        _srgb_to_linear(_rgb01(b))
    ) * t
    rgb = _linear_to_srgb(oklab_to_rgb(lab))
    return tuple(int(round(v * 255)) for v in rgb)  # type: ignore[return-value]


# --------------------------------------------------------------------------- #
# Theme loading
# --------------------------------------------------------------------------- #
def _fallback_ramp(roles: dict[str, tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    bg = roles["background"]
    accent = roles["accent"]
    hi = roles["accent_hi"]
    white = (255, 255, 255)
    return [
        bg,
        mix_srgb(bg, accent, 0.40),
        accent,
        hi,
        mix_srgb(hi, white, 0.40),
    ]


def load_themes() -> dict[str, dict]:
    """All themes, with roles as sRGB tuples and ``ramp`` as a list of stops."""
    data = tomllib.loads(COLORS_FILE.read_text())
    themes: dict[str, dict] = {}
    for name, raw in data.items():
        if name.startswith("_"):
            continue
        roles = {
            k: _hex_rgb(v)
            for k, v in raw.items()
            if k in ROLES
        }
        missing = [r for r in ("background", "accent", "accent_hi") if r not in roles]
        if missing:
            raise ValueError(f"theme {name!r} is missing roles: {', '.join(missing)}")
        for role, fallback in (
            ("surface_dim", roles["background"]),
            ("accent_dim", roles["accent"]),
        ):
            roles.setdefault(role, fallback)
        ramp = [_hex_rgb(s) for s in raw.get("ramp", [])]
        if len(ramp) < 2:
            ramp = _fallback_ramp(roles)
        themes[name] = {**roles, "ramp": ramp}
    return themes


def ramp_lut(stops: list[tuple[int, int, int]], size: int = LUT_SIZE) -> np.ndarray:
    """Dense linear-RGB lookup table sampled from an sRGB ramp in OKLab."""
    srgb = np.asarray(stops, dtype=np.float64) / 255.0
    lab = rgb_to_oklab(_srgb_to_linear(srgb))
    pos = np.linspace(0.0, 1.0, len(stops))
    target = np.linspace(0.0, 1.0, size)
    dense = np.stack([np.interp(target, pos, lab[:, c]) for c in range(3)], axis=-1)
    return oklab_to_rgb(dense).astype(np.float32)


# --------------------------------------------------------------------------- #
# Spatial mix field
# --------------------------------------------------------------------------- #
def _mix_field(
    shape: tuple[int, int], mode: str, seed: int, device: torch.device
) -> torch.Tensor:
    """Spatial scalar field t(x, y) in [0, 1] that selects/blends themes."""
    H, W = shape
    yy = torch.linspace(0.0, 1.0, H, device=device)
    xx = torch.linspace(0.0, 1.0, W, device=device)
    Y, X = torch.meshgrid(yy, xx, indexing="ij")

    if mode == "gradient":
        t = (X + Y) / 2.0
    elif mode == "radial":
        t = torch.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2) * 1.41421356
    elif mode == "angular":
        t = torch.atan2(Y - 0.5, X - 0.5) / (2.0 * math.pi) + 0.5
    elif mode == "zones":
        # Real Voronoi cells: jittered sites, nearest-site index evaluated on a
        # small grid and then upsampled with nearest-neighbour.
        n = 14
        g = torch.Generator().manual_seed(seed)
        sites = torch.rand((n, 2), generator=g)
        gw = min(192, W)
        gh = max(2, round(gw * H / W))
        gx = torch.linspace(0.0, 1.0, gw)
        gy = torch.linspace(0.0, 1.0, gh)
        GY, GX = torch.meshgrid(gy, gx, indexing="ij")
        idx = torch.zeros((gh, gw), dtype=torch.float32)
        best_d = torch.full((gh, gw), float("inf"))
        for i in range(n):
            sx, sy = float(sites[i, 0]), float(sites[i, 1])
            d = (GX - sx) ** 2 + (GY - sy) ** 2
            take = d < best_d
            best_d = torch.where(take, d, best_d)
            idx = torch.where(take, torch.full_like(idx, i / (n - 1)), idx)
        t = F.interpolate(
            idx.view(1, 1, gh, gw), size=(H, W), mode="nearest"
        ).view(H, W)
    else:  # "clouds": multi-octave organic field
        t = torch.zeros((H, W), device=device)
        weights = (0.55, 0.25, 0.14, 0.06)
        for i, ((gy, gx), w) in enumerate(zip(((4, 4), (9, 9), (18, 18), (36, 36)), weights)):
            g = torch.Generator().manual_seed(seed + i)
            low = torch.rand((gy, gx), generator=g).to(device)
            t += w * F.interpolate(
                low.view(1, 1, gy, gx), size=(H, W), mode="bilinear", align_corners=False
            ).view(H, W)
        lo, hi = float(t.min()), float(t.max())
        t = (t - lo) / max(hi - lo, 1e-8)

    t = torch.clamp(t.to(device), 0.0, 1.0)
    lo, hi = float(t.min()), float(t.max())
    if hi - lo > 1e-6:
        t = (t - lo) / (hi - lo)
    return t


# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
@dataclass
class Palette:
    """Per-pixel colour sampler built from one or more themes."""

    names: tuple[str, ...]
    luts: torch.Tensor  # (N, K, 3) linear RGB
    theme_index: torch.Tensor  # (H, W) long
    theme_frac: torch.Tensor  # (H, W) float
    shape: tuple[int, int]

    @property
    def device(self) -> torch.device:
        return self.luts.device

    def sample(self, u: float | torch.Tensor) -> torch.Tensor:
        """Map a scalar field (or a constant) to linear RGB, shape (H, W, 3)."""
        H, W = self.shape
        if not torch.is_tensor(u):
            u = torch.full((H, W), float(u), dtype=torch.float32, device=self.device)
        elif u.dim() == 0:
            u = u.expand(H, W)
        u = u.clamp(0.0, 1.0)
        K = self.luts.shape[1]
        pos = u * (K - 1)
        i0 = pos.floor().long().clamp(0, K - 2)
        frac = (pos - i0.float()).clamp(0.0, 1.0).unsqueeze(-1)

        k0 = self.theme_index
        k1 = (k0 + 1).clamp(max=self.luts.shape[0] - 1)
        left = self._lerp(k0, i0, frac)
        right = self._lerp(k1, i0, frac)
        return left + (right - left) * self.theme_frac.unsqueeze(-1)

    def _lerp(self, theme: torch.Tensor, i0: torch.Tensor, frac: torch.Tensor) -> torch.Tensor:
        c0 = self.luts[theme, i0]
        c1 = self.luts[theme, i0 + 1]
        return c0 + (c1 - c0) * frac

    def color_at(self, u: float) -> torch.Tensor:
        """Constant colour for a scalar level (used by the material style)."""
        K = self.luts.shape[1]
        pos = min(max(u, 0.0), 1.0) * (K - 1)
        i0 = min(int(pos), K - 2)
        frac = pos - i0
        c0 = self.luts[0, i0]
        c1 = self.luts[0, i0 + 1]
        return c0 + (c1 - c0) * frac


def resolve_palette(
    names: list[str],
    shape: tuple[int, int],
    mix_mode: str,
    seed: int,
    device: torch.device,
) -> Palette:
    """Build a :class:`Palette` for one or more themes."""
    if not names:
        raise ValueError("at least one colour theme is required")
    if mix_mode not in MIX_MODES:
        raise ValueError(f"unknown mix mode: {mix_mode!r}")
    themes = load_themes()
    for n in names:
        if n not in themes:
            raise ValueError(
                f"unknown colour theme: {n!r}. Available: {', '.join(sorted(themes))}"
            )

    luts = np.stack([ramp_lut(themes[n]["ramp"]) for n in names]).astype(np.float32)
    luts_t = torch.from_numpy(luts).to(device)

    H, W = shape
    t = _mix_field(shape, mix_mode, seed, device)
    N = len(names)
    if N == 1:
        k = torch.zeros((H, W), dtype=torch.long, device=device)
        frac = torch.zeros((H, W), dtype=torch.float32, device=device)
    elif mix_mode == "zones":
        k = (t * (N - 1) + 0.5).floor().long().clamp(0, N - 1)
        frac = torch.zeros_like(t)
    else:
        p = t * (N - 1)
        k = p.floor().long().clamp(0, N - 2)
        frac = (p - k.float()).clamp(0.0, 1.0)

    return Palette(
        names=tuple(names),
        luts=luts_t,
        theme_index=k,
        theme_frac=frac,
        shape=shape,
    )
