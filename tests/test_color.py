import numpy as np
import torch

from isinglass import colors


def test_srgb_linear_roundtrip():
    x = np.linspace(0.0, 1.0, 64)
    lin = colors._srgb_to_linear(x)
    back = colors._linear_to_srgb(lin)
    assert np.allclose(x, back, atol=1e-6)


def test_oklab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.random((32, 3))
    lab = colors.rgb_to_oklab(rgb)
    back = colors.oklab_to_rgb(lab)
    assert np.allclose(rgb, back, atol=1e-5)


def test_theme_has_ramp():
    themes = colors.load_themes()
    assert "ossidiana" in themes
    for name, theme in themes.items():
        assert len(theme["ramp"]) >= 2, name


def test_palette_sample_range_and_shape():
    pal = colors.resolve_palette(["ossidiana"], (24, 40), "clouds", 3, torch.device("cpu"))
    out = pal.sample(0.5)
    assert out.shape == (24, 40, 3)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0 + 1e-6


def test_palette_single_theme_is_constant():
    pal = colors.resolve_palette(["ossidiana"], (8, 8), "zones", 1, torch.device("cpu"))
    a = pal.sample(0.25)
    b = pal.sample(0.25)
    assert torch.allclose(a, b)
    assert torch.allclose(a, a[0, 0].expand_as(a))


def test_ramp_lut_endpoints():
    theme = colors.load_themes()["ossidiana"]
    lut = colors.ramp_lut(theme["ramp"])
    assert lut.shape == (colors.LUT_SIZE, 3)
    assert np.allclose(lut[0], colors._srgb_to_linear(np.asarray(theme["ramp"][0]) / 255.0), atol=1e-4)
    assert np.allclose(lut[-1], colors._srgb_to_linear(np.asarray(theme["ramp"][-1]) / 255.0), atol=1e-4)
