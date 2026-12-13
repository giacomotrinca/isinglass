"""Generate the README hero from a real 64x64 Isinglass run.

The lattice in the hero is not decoration: it is a small thermal RFIM
configuration drawn as domain-wall paths. Regenerate with::

    python tools/make_hero.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from isinglass import model

SIZE = 64
SEED = 1337
TEMPERATURE = 1.80
DISORDER = 0.30
CORRELATION = 2.0
SWEEPS = 500


def wall_paths(s: torch.Tensor) -> str:
    """SVG path data for every up/down domain boundary."""
    grid = s.cpu().numpy()
    n = grid.shape[0]
    segs: list[str] = []
    for i in range(n):
        for j in range(n):
            if j + 1 < n and grid[i, j] != grid[i, j + 1]:
                segs.append(f"M{j + 1} {i}L{j + 1} {i + 1}")
            if i + 1 < n and grid[i, j] != grid[i + 1, j]:
                segs.append(f"M{j} {i + 1}L{j + 1} {i + 1}")
    return "".join(segs)


def main() -> None:
    s = model.thermal(
        (SIZE, SIZE),
        TEMPERATURE,
        DISORDER,
        0.0,
        SWEEPS,
        SEED,
        torch.device("cpu"),
        correlation=CORRELATION,
    )
    d = wall_paths(s)
    walls = (
        f'<path d="{d}" fill="none" stroke="#FF4D0A" stroke-width="1.15" '
        f'stroke-opacity="0.16" stroke-linecap="round"/>'
        f'<path d="{d}" fill="none" stroke="#FF6A1F" stroke-width="0.52" '
        f'stroke-opacity="0.55" stroke-linecap="round"/>'
        f'<path d="{d}" fill="none" stroke="#FFC98A" stroke-width="0.20" '
        f'stroke-opacity="0.95" stroke-linecap="round"/>'
    )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="360"
     viewBox="0 0 1200 360" role="img" aria-labelledby="title desc">
  <title id="title">Isinglass</title>
  <desc id="desc">Isinglass turns a GPU Random Field Ising Model into desktop wallpapers. The panel on the right is a real 64 by 64 spin lattice with domain walls drawn as molten-glass filaments.</desc>
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#05070A"/>
      <stop offset="0.55" stop-color="#0B1118"/>
      <stop offset="1" stop-color="#101820"/>
    </linearGradient>
    <radialGradient id="warm" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#D93A0B" stop-opacity="0.30"/>
      <stop offset="0.55" stop-color="#7A1406" stop-opacity="0.10"/>
      <stop offset="1" stop-color="#7A1406" stop-opacity="0"/>
    </radialGradient>
  </defs>

  <rect width="1200" height="360" rx="28" fill="url(#bg)"/>
  <rect x="0.5" y="0.5" width="1199" height="359" rx="27.5" fill="none" stroke="#1B2733"/>

  <g id="title-block" transform="translate(64 54)">
    <text x="0" y="0" font-family="ui-monospace, SFMono-Regular, Menlo, monospace"
          font-size="17" letter-spacing="4.5" fill="#8A8A94">RFIM WALLPAPERS</text>
    <text x="0" y="104" font-family="Iowan Old Style, Palatino Linotype, Palatino, Georgia, serif"
          font-size="104" font-weight="700" letter-spacing="-4" fill="#FFF6E8">Isinglass</text>
    <text x="0" y="166" font-family="Segoe UI, Helvetica Neue, Arial, sans-serif"
          font-size="27" fill="#D8CFC4">Statistical mechanics, cast in glass.</text>
    <text x="0" y="210" font-family="Segoe UI, Helvetica Neue, Arial, sans-serif"
          font-size="20" fill="#9A948C">One spin per simulated pixel. Domain walls, Barkhausen</text>
    <text x="0" y="238" font-family="Segoe UI, Helvetica Neue, Arial, sans-serif"
          font-size="20" fill="#9A948C">avalanches and critical Ising, rendered at 4K.</text>

    <g transform="translate(0 284)">
      <rect x="0" y="-18" width="520" height="40" rx="8" fill="#070B10" stroke="#1B2733"/>
      <text x="16" y="8" font-family="ui-monospace, SFMono-Regular, Menlo, monospace"
            font-size="16" fill="#FF7A2F">isinglass --preset ossidiana</text>
    </g>
  </g>

  <g id="project-proof" transform="translate(760 36)">
    <rect x="0" y="0" width="376" height="288" rx="18" fill="#070B10" stroke="#1B2733"/>
    <circle cx="188" cy="144" r="132" fill="url(#warm)"/>
    <g transform="translate(86 26) scale(3.2)">
      {walls}
    </g>
    <text x="24" y="26" font-family="ui-monospace, SFMono-Regular, Menlo, monospace"
          font-size="15" fill="#6F6A64">64 × 64 RFIM · T = {TEMPERATURE} · ξ = {CORRELATION:g}</text>
    <g transform="translate(24 254)" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="14">
      <text fill="#8A8A94">wall</text>
      <rect x="44" y="-11" width="64" height="12" rx="3" fill="#FF6A1F"/>
      <text x="124" fill="#8A8A94">core</text>
      <rect x="168" y="-11" width="64" height="12" rx="3" fill="#FFC98A"/>
      <text x="248" fill="#8A8A94">obsidian</text>
      <rect x="322" y="-11" width="30" height="12" rx="3" fill="#0B1118" stroke="#1B2733"/>
    </g>
  </g>
</svg>
'''
    out = Path(__file__).resolve().parent.parent / "assets" / "readme" / "hero.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg)
    print(f"wrote {out} ({len(d)} wall path chars)")


if __name__ == "__main__":
    main()
