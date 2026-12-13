<div align="center">

<img src="assets/readme/hero.svg" width="100%" alt="Isinglass: statistical mechanics, cast in glass. A 64 by 64 RFIM lattice with domain walls drawn as molten-glass filaments.">

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea43f)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/giacomotrinca/isinglass?color=FF6A1F)](https://github.com/giacomotrinca/isinglass/releases)

</div>

## Gallery

Real output at 1280×720. Each preview links to the full PNG.

| Obsidian and ember | Avalanche archipelago |
|:---:|:---:|
| [![Obsidian field with one glowing ember core](examples/ossidiana.webp)](examples/ossidiana.png) | [![Faceted T=0 avalanche domains as glowing islands](examples/fiamma.webp)](examples/fiamma.png) |
| `--preset ossidiana` | `--preset fiamma` |

| Ash near T<sub>c</sub> | Random-bond glass |
|:---:|:---:|
| [![Fine grey ash texture with a soft bright region](examples/cenere.webp)](examples/cenere.png) | [![Blue roughened domain walls from bond disorder](examples/vetro.webp)](examples/vetro.png) |
| `--preset cenere` | `--preset vetro` |

| Minority islands | Strong-disorder chaos |
|:---:|:---:|
| [![Blue minority islands in a dark sea](examples/isole.webp)](examples/isole.png) | [![Dense magenta fragmented domains](examples/caos.webp)](examples/caos.png) |
| `--preset isole` | `--preset caos` |

| Critical Ising | Static material |
|:---:|:---:|
| [![Violet scale-invariant walls at the critical temperature](examples/critico.webp)](examples/critico.png) | [![Soft green aurora backdrop](examples/material.webp)](examples/material.png) |
| `--preset critico` | `--style material --colors aurora` |

## About

Isinglass is a GPU Random Field Ising Model that writes wallpapers. It simulates a spin lattice with one spin per simulated pixel, then renders the domain walls as lit seams of molten glass. The walls, junctions and avalanche scars come from the Monte Carlo state, not from a tiled texture.

Each run writes one folder with the PNG, a WebP preview, the full parameter set and the cached spin state. The state makes the look cheap to iterate: `--from-state` re-renders a frame without running the model again.

Three regimes share the same pipeline. Finite-temperature Metropolis gives critical Ising and pinned domain walls. A T=0 field ramp gives Barkhausen avalanches and faceted islands. Edwards–Anderson bonds give a random-bond ferromagnet or a spin glass. `--correlation`, `--focus` and `--temp-gradient` change the composition without changing the Hamiltonian.

## Quickstart

Requires Python 3.11+ and PyTorch 2.0+. A CUDA GPU is optional.

```bash
git clone https://github.com/giacomotrinca/isinglass.git
cd isinglass
python -m venv .venv && source .venv/bin/activate

# Pick the wheel for your machine:
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA 12.6
# pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only

pip install -e .
isinglass --preset ossidiana
```

The default output goes to `~/Pictures/isinglass/`. A 720p frame takes about a second on an RTX 3060 with the default preset.

## How a frame is made

1. The quenched field is sampled on the CPU from `--seed`. `--correlation ξ` turns white noise into a smooth field with a correlation length of ξ cells.
2. Spins relax on the GPU. `thermal` runs checkerboard Metropolis at finite temperature; `avalanche` ramps the external field at T=0 and records the Barkhausen bursts.
3. The renderer upsamples the lattice to the output size, removes one-spin islands, and computes an approximate signed distance to each domain wall.
4. The wall field is shaded with a normal map, composited in linear RGB, bloomed, tone-mapped with ACES, then converted to sRGB with grain and dithering.

The simulation and the renderer are separate. `--from-state` re-renders a cached state without running the model again, which is how you can change exposure, bloom or colour without paying for the Monte Carlo.

## Presets

Seven recipes live in [`isinglass/presets.toml`](isinglass/presets.toml). A preset bundles physics and look; every value can be overridden on the command line.

| Preset | Physics | Character |
|---|---|---|
| `ossidiana` *(default)* | RFIM · thermal, T=1.15, Δ=0.22, ξ=6 | Cold obsidian field, one warm focal domain, sparse walls |
| `fiamma` | RFIM · avalanche, Δ=1.2, ξ=8 | T=0 islands faceted by the lattice, stopped at m ≈ −0.25 |
| `cenere` | RFIM · thermal, T=2.05, Δ=0.55, ξ=2 | Fine ash just below the clean T<sub>c</sub>, held together by correlated disorder |
| `vetro` | Edwards–Anderson · thermal, J<sub>0</sub>=1, σ=0.45 | Roughened domain walls from bond disorder, no avalanches |
| `isole` | RFIM · avalanche, Δ=1.1, ξ=6 | Minority islands in a majority sea, stopped at m ≈ −0.4 |
| `caos` | RFIM · avalanche, Δ=2.6, ξ=1.5 | Strong disorder, fragmented stained-glass chaos |
| `critico` | RFIM · thermal, T=2.269, Δ=0.08 | Scale-invariant critical Ising walls at T<sub>c</sub> |

```bash
isinglass --preset ossidiana
isinglass --preset fiamma --seed 7
isinglass --preset vetro --resolution qhd
```

`--list-presets` prints the recipes, and each field in the TOML can be overridden directly:

```bash
isinglass --preset ossidiana --temperature 1.05 --focus 0.5
isinglass --preset caos --disorder 3.2 --target-m -0.2
```

## Colours

Themes are plain TOML in [`isinglass/colors.toml`](isinglass/colors.toml). Each theme has five roles and an optional `ramp` of sRGB stops. Ramps are interpolated in OKLab, so the mid-tones stay clean instead of turning muddy.

```bash
isinglass --list-colors
isinglass --colors plasma
isinglass --colors plasma,lime --mix clouds
isinglass --colors neon,cobalt --mix zones
```

`--mix` controls how two or more themes share the frame:

| Mode | Shape |
|---|---|
| `clouds` | Multi-octave organic field (default) |
| `gradient` | Diagonal sweep |
| `radial` | Centre to edges |
| `angular` | Sweep around the centre |
| `zones` | Jittered Voronoi cells |

A single `--colors` name ignores `--mix`. Eighteen themes ship with the package, including `ossidiana`, `braci`, `plasma`, `matrix`, `neon`, `synthwave`, `abyss`, `aurora`, `cobalt`, `graphite`, `solar` and `lava`.

## Output layout

Every run is a self-contained folder under `--out-dir` (default `~/Pictures/isinglass`):

```text
~/Pictures/isinglass/
├── 2026-12-10/
│   └── 143205__ossidiana__ossidiana__2560x1440__s1337/
│       ├── image.png
│       ├── preview.webp
│       ├── meta.json
│       └── state.pt
├── sheets/
│   └── 2026-12-10__ossidiana__seed-scan.webp
├── latest/
│   ├── ossidiana.png -> ../2026-12-10/.../image.png
│   └── ossidiana__braci.png -> ../2026-12-10/.../image.png
└── index.jsonl
```

`meta.json` records the preset, seed, simulation parameters, look settings, timings, metrics and SHA-256. `index.jsonl` appends one JSON line per run, so gallery scripts do not have to crawl the tree. `latest/` links the newest frame for each preset and preset+theme pair.

Useful output flags:

| Flag | Effect |
|---|---|
| `--out-dir DIR` | Change the root |
| `--flat` + `--name STEM` | Write directly into a directory, for docs or CI |
| `--out PATH` | Write one exact file and bypass the run folder |
| `--format png\|webp` | Output format |
| `--no-state` | Skip `state.pt` |
| `--no-preview` | Skip `preview.webp` |
| `--json` | Print the run metadata as JSON |
| `--from-state PATH` | Render a cached state instead of simulating |

`--flat` writes an image, a `.json` sidecar and an `.pt` state next to it. `--out` writes the image to exactly the path you give it (`.png` or `.webp`), with the same sidecars. Both refuse to overwrite existing files unless you pass `--force`.

State files are loaded as plain data, never as code, so a `.pt` from someone else is safe to open.

A cached state is enough to iterate on the look. Physics, preset, seed, colours and look default to the saved run; look and colour flags override them, `--preset` swaps in another preset's look, and physics flags are rejected because the state is already simulated:

```bash
isinglass --from-state ~/Pictures/isinglass/2026-12-10/143205__ossidiana__ossidiana__2560x1440__s1337/state.pt \
  --colors braci --exposure 1.1 --bloom 0.8
```

## Seed scan

`--seed-scan N` simulates N seeds on the same lattice as the final frame, renders a preview at 640 px wide, scores it on wall density, mean luminance and clipping, keeps a contact sheet, and renders the winner at the requested resolution.

```bash
isinglass --preset ossidiana --seed-scan 8
isinglass --preset fiamma --seed-scan 12 --resolution qhd
```

Each seed costs one full simulation; only the render is cheaper. Progress is printed to stderr, so `--json` output stays parseable. The contact sheet lands in `sheets/`. The scorer is a heuristic, not a guarantee. Look at the sheet and pick a seed by eye when the heuristic disagrees.

## Physics

The Hamiltonian is

```text
H = −J Σ_<ij> s_i s_j − Σ_i h_i s_i − H_ext Σ_i s_i,    h_i ~ N(0, Δ)
```

`thermal` runs finite-temperature Metropolis on the checkerboard sublattice. `avalanche` ramps `H_ext` at T=0 and relaxes synchronously; the monotone ferromagnetic process makes the fixed point independent of update order, so each burst is a well-defined Barkhausen avalanche. `ea` replaces the random field with random bonds `J_ij = J0 + N(0, σ)`, which gives a random-bond ferromagnet at `J0 > 0` and a spin glass at `J0 = 0`.

Two visual controls stay physical:

- `--correlation ξ` correlates the quenched field over ξ cells. White noise pins single sites and renders as speckle; a correlated field produces connected domains.
- `--focus` adds a Gaussian external-field blob. It grows one large domain and gives the frame a subject. `--temp-gradient` varies the heat-bath temperature across the frame, so domain size changes from one side to the other.

At `T = 2.269` and `Δ = 0` the clean 2D Ising model is critical. The `critico` preset keeps a small Δ so the walls do not collapse into a single interface.

## CLI reference

```text
Sizing    --resolution {hd,fhd,qhd,uhd,native}   output size
          --width N  --height N                  free-form size
          --sim-scale F                          simulate at a fraction of output size
Model     --model {rfim,ea}                      lattice model
          --mode {thermal,avalanche}             dynamics (ea: thermal only)
Preset    --preset NAME                          parameter recipe
Physics   --disorder Δ                           quenched-field width
          --correlation ξ                        field correlation length
          --temperature T  --temp-gradient G     thermal dynamics
          --focus F  --focus-radius R            compositional field blob
          --field H                              uniform external field
          --j0 J0  --j-std σ                     Edwards–Anderson bonds
          --sweeps N  --ramp-steps N  --target-m M
          --nucleate                             seed one up-spin at the centre
Look      --colors A[,B,...]                     one or more themes
          --mix {clouds,gradient,radial,angular,zones}
          --style {texture,material}
          --exposure  --bloom  --wall-width  --grain  --vignette
Output    --out-dir  --flat  --name  --out
          --format {png,webp}  --quality  --force
          --no-state  --no-preview  --json  --from-state
Seeds     --seed N  --seed-scan N
Info      --list-colors  --list-presets  --version  --cpu
```

## Reproducibility and limits

The quenched field, Edwards–Anderson bonds and render grain come from CPU generators seeded by `--seed`. The same seed gives the same disorder across machines and PyTorch versions. The Monte Carlo stream uses the device RNG, so the same seed reproduces a frame on the same GPU and PyTorch version; a different GPU architecture may produce a different spin configuration.

`--sim-scale 1.0` is the honest one-spin-per-pixel mode. Lower values simulate fewer spins and upsample the lattice, which is faster and gives larger domains, at the cost of fine detail. Most presets use 0.5 to 0.6; `vetro` and `caos` use 1.0.

At 4K the lattice holds 8.3 million spins. A CUDA GPU is recommended; the CPU fallback works but is slow. The renderer keeps several float32 fields at output resolution, so memory scales with the output size, not with the simulation size.

## Prebuilt binaries

Each tagged release ships standalone Linux executables built with PyInstaller. Python is not required on the target machine.

| Artifact | Target |
|---|---|
| `isinglass-<ver>-x86_64-cpu` | x86_64 Linux, CPU only |
| `isinglass-<ver>-x86_64-cuda12` | x86_64 Linux with an NVIDIA GPU |
| `isinglass-<ver>-aarch64-cpu` | 64-bit ARM Linux |

Download them from [GitHub Releases](https://github.com/giacomotrinca/isinglass/releases) and verify them against `SHA256SUMS`.

```bash
chmod +x isinglass-*-x86_64-cpu
./isinglass-*-x86_64-cpu --preset ossidiana --resolution qhd
```

The CUDA build bundles the CUDA runtime but still needs the NVIDIA driver (`libcuda.so.1`). Without a GPU it falls back to the CPU. At about 3.5 GB it is split into parts under GitHub's 2 GiB asset cap; reassemble it before running:

```bash
cat isinglass-<ver>-x86_64-cuda12.part* > isinglass-cuda12
chmod +x isinglass-cuda12
./isinglass-cuda12 --preset ossidiana
```

## Contributing

Themes and presets are data. Add an entry to [`isinglass/colors.toml`](isinglass/colors.toml) or [`isinglass/presets.toml`](isinglass/presets.toml), then check it with `--list-colors` or `--list-presets`.

The test suite runs on CPU and does not need a GPU:

```bash
pip install -e ".[dev]"
pytest -q
```

Bug reports and new parameter regimes are welcome in the [issue tracker](https://github.com/giacomotrinca/isinglass/issues).

## References

- J. P. Sethna, K. A. Dahmen, C. R. Myers, *Crackling noise*, Nature 410, 242 (2001). [doi:10.1038/35065675](https://doi.org/10.1038/35065675)
- Y. Imry, S.-k. Ma, *Random-field instability of the ordered state of continuous symmetry*, Phys. Rev. Lett. 35, 1399 (1975). [doi:10.1103/PhysRevLett.35.1399](https://doi.org/10.1103/PhysRevLett.35.1399)
- A. A. Middleton, *Asymptotic uniqueness of the sliding state for charge-density waves*, Phys. Rev. Lett. 68, 670 (1992). [doi:10.1103/PhysRevLett.68.670](https://doi.org/10.1103/PhysRevLett.68.670)
- S. F. Edwards, P. W. Anderson, *Theory of spin glasses*, J. Phys. F 5, 965 (1975). [doi:10.1088/0305-4608/5/5/017](https://doi.org/10.1088/0305-4608/5/5/017)
- L. Onsager, *Crystal statistics. I. A two-dimensional model with an order-disorder transition*, Phys. Rev. 65, 117 (1944). [doi:10.1103/PhysRev.65.117](https://doi.org/10.1103/PhysRev.65.117)

## License

MIT. Isinglass 2.0 is the renamed `rfim-wallpaper`, rebuilt around the current renderer.
