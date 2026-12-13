import numpy as np
import torch

from isinglass import colors, render
from isinglass.render.post import low_freq_noise


def _palette(shape, device="cpu"):
    return colors.resolve_palette(["ossidiana"], shape, "clouds", 3, torch.device(device))


def test_render_texture_shape_and_metrics():
    H, W = 72, 128
    s = torch.ones((48, 80))
    s[:, 30:] = -1
    activity = torch.zeros_like(s)
    pal = _palette((H, W))
    img, metrics = render.render_texture(
        s, activity, pal, seed=5, bloom=0.2, wall_width=1.0, grain=0.0
    )
    assert img.shape == (H, W, 3)
    assert img.dtype == np.uint8
    for key in ("L_mean", "L_p05", "L_p95", "wall_density", "clipped_high", "clipped_low"):
        assert key in metrics
    assert 0.0 <= metrics["wall_density"] <= 1.0


def test_render_texture_deterministic():
    H, W = 40, 64
    s = torch.sign(torch.randn((24, 40), generator=torch.Generator().manual_seed(1)))
    activity = torch.zeros_like(s)
    pal = _palette((H, W))
    a, _ = render.render_texture(s, activity, pal, seed=9, grain=0.01)
    b, _ = render.render_texture(s, activity, pal, seed=9, grain=0.01)
    assert np.array_equal(a, b)


def test_render_material():
    pal = _palette((48, 64))
    img, metrics = render.render_material(pal, seed=2, grain=0.0)
    assert img.shape == (48, 64, 3)
    assert "L_mean" in metrics


def test_low_freq_noise_is_centred_and_not_clipped():
    x = low_freq_noise((360, 640), 5, torch.device("cpu"), scale=3)
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert abs(float(x.mean()) - 0.5) < 0.05
    assert float((x == 0).float().mean()) < 0.01
