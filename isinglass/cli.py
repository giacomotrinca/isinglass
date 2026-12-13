"""Command-line interface for Isinglass."""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image

from . import __version__, colors, model, output, presets, render
from ._paths import default_output_dir
from .filters import resize

RESOLUTIONS = {
    "hd": (1280, 720),
    "fhd": (1920, 1080),
    "qhd": (2560, 1440),
    "uhd": (3840, 2160),
}
MIN_HD = (1280, 720)

MODES = ("thermal", "avalanche")
MODELS = ("rfim", "ea")
SCAN_WIDTH = 640
DEFAULT_SEED = 1337

# Flags that describe the simulation itself. A cached state already fixes them,
# so they are rejected together with --from-state instead of being ignored.
PHYSICS_FLAGS = (
    "model", "mode", "disorder", "correlation", "j0", "j_std", "temperature",
    "temp_gradient", "focus", "focus_radius", "focus_x", "focus_y", "field",
    "sweeps", "ramp_steps", "target_m", "nucleate", "sim_scale",
)


def detect_native() -> tuple[int, int]:
    """Resolution of the active monitor (minimum HD); FHD fallback."""
    try:
        raw = subprocess.run(
            ["hyprctl", "monitors", "-j"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        monitors = json.loads(raw)
        if monitors:
            m = monitors[0]
            return max(int(m["width"]), MIN_HD[0]), max(int(m["height"]), MIN_HD[1])
    except Exception:
        pass
    return RESOLUTIONS["fhd"]


def resolve_resolution(name: str, width: int | None, height: int | None) -> tuple[int, int]:
    if width and height:
        return width, height
    if name != "native":
        return RESOLUTIONS[name]
    return detect_native()


def _swatch(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    return f"\x1b[48;2;{r};{g};{b}m   \x1b[0m"


def _list_colors() -> None:
    print("Colour themes (edit isinglass/colors.toml):")
    for name, t in colors.load_themes().items():
        ramp = "".join(_swatch(c) for c in t["ramp"][:6])
        print(f"  {name:<10} {ramp}  bg {_swatch(t['background'])} acc {_swatch(t['accent'])} hi {_swatch(t['accent_hi'])}")


def _list_presets() -> None:
    print("Simulation presets (edit isinglass/presets.toml):")
    for name, p in presets.load_presets().items():
        physics = ", ".join(
            f"{k}={v}"
            for k, v in p.items()
            if k in ("model", "mode", "temperature", "disorder", "correlation", "target_m")
        )
        print(f"  {name:<10} {physics}")


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent.parent), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return None


def _simulate(
    shape: tuple[int, int],
    model_name: str,
    mode: str,
    phys: dict,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, W = shape
    if model_name == "ea":
        s = model.ea(
            (H, W),
            phys["temperature"],
            phys["j0"],
            phys["j_sigma"],
            phys["field"],
            phys["sweeps"],
            seed,
            device,
            correlation=phys["correlation"],
            focus=phys["focus"],
            focus_radius=phys["focus_radius"],
            focus_center=(phys["focus_x"], phys["focus_y"]),
        )
        return s, torch.zeros((H, W), dtype=torch.float32, device=device)
    if mode == "thermal":
        s = model.thermal(
            (H, W),
            phys["temperature"],
            phys["disorder"],
            phys["field"],
            phys["sweeps"],
            seed,
            device,
            correlation=phys["correlation"],
            temp_gradient=phys["temp_gradient"],
            focus=phys["focus"],
            focus_radius=phys["focus_radius"],
            focus_center=(phys["focus_x"], phys["focus_y"]),
        )
        return s, torch.zeros((H, W), dtype=torch.float32, device=device)
    return model.avalanche(
        (H, W),
        phys["disorder"],
        phys["target_m"],
        phys["ramp_steps"],
        seed,
        device,
        correlation=phys["correlation"],
        nucleate=phys["nucleate"],
    )


def _validate_physics(model_name: str, mode: str, phys: dict) -> None:
    """Reject parameters the dynamics cannot run with, before any work is done."""
    if mode == "avalanche":
        if phys["disorder"] <= 0:
            raise ValueError("--disorder must be > 0 in avalanche mode")
        if phys["ramp_steps"] < 1:
            raise ValueError("--ramp-steps must be at least 1")
        return
    if phys["temperature"] <= 0:
        hint = "; use --mode avalanche for T = 0" if model_name == "rfim" else ""
        raise ValueError(f"--temperature must be > 0{hint}")
    if phys["sweeps"] < 0:
        raise ValueError("--sweeps must be >= 0")


def _score(metrics: dict) -> float:
    target_wall = 0.085
    return (
        -4.0 * abs(metrics.get("wall_density", 0.0) - target_wall)
        - 1.5 * abs(metrics.get("L_mean", 0.0) - 0.13)
        - 6.0 * metrics.get("clipped_high", 0.0)
        - 2.0 * metrics.get("clipped_low", 0.0)
    )


def _seed_scan(
    *,
    count: int,
    preset_name: str,
    model_name: str,
    mode: str,
    phys: dict,
    palette_factory,
    sim_size: tuple[int, int],
    out_size: tuple[int, int],
    render_kwargs: dict,
    out_root: Path,
    device: torch.device,
    base_seed: int,
) -> int:
    """Try several seeds, return the best one.

    Each seed is simulated on the same lattice as the final frame, because the
    disorder realisation depends on the lattice shape as well as on the seed:
    a smaller lattice would score an unrelated configuration. Only the render is
    done at preview size. Progress goes to stderr, so ``--json`` stays parseable.
    """
    out_h, out_w = out_size
    w = min(SCAN_WIDTH, out_w)
    h = max(2, round(w * out_h / out_w))
    sim_h, sim_w = sim_size
    print(f"Seed scan: {count} seeds, lattice {sim_w}x{sim_h}, preview {w}x{h} …", file=sys.stderr)
    scored: list[tuple[float, int, dict]] = []
    with tempfile.TemporaryDirectory(prefix="isinglass-scan-") as tmp:
        thumb_items: list[tuple[Path, str]] = []
        tmp_path = Path(tmp)
        for i in range(count):
            seed = base_seed + i
            t0 = time.perf_counter()
            s, activity = _simulate(sim_size, model_name, mode, phys, seed, device)
            if sim_w > w:
                # Area-average: bilinear decimation of ±1 spins would alias.
                s = resize(s, (h, w), mode="area")
                activity = resize(activity, (h, w), mode="area")
            pal = palette_factory((h, w), seed)
            img, metrics = render.render_texture(s, activity, pal, seed=seed, **render_kwargs)
            score = _score(metrics)
            scored.append((score, seed, metrics))
            path = tmp_path / f"seed_{seed}.png"
            output.save_image(img, path, "png")
            thumb_items.append((path, f"s{seed}  wall={metrics['wall_density']:.3f}  L={metrics['L_mean']:.2f}"))
            print(
                f"  seed {seed}: score {score:+.3f} · walls {metrics['wall_density']:.3f} "
                f"· L {metrics['L_mean']:.2f} · {time.perf_counter() - t0:.1f}s",
                file=sys.stderr,
            )
        best_score, best_seed, _ = max(scored, key=lambda x: x[0])
        sheet = out_root / "sheets" / f"{datetime.now().strftime('%Y-%m-%d')}__{output.slug(preset_name)}__seed-scan.webp"
        output.contact_sheet(thumb_items, sheet)
        print(f"  best seed: {best_seed} (score {best_score:+.3f}) → {sheet}", file=sys.stderr)
    return best_seed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="isinglass",
        description="Isinglass — GPU-accelerated Random Field Ising Model art.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--preset", type=str, default=None, help="simulation preset from presets.toml")
    ap.add_argument("--list-presets", action="store_true", help="list presets and exit")
    ap.add_argument("--colors", type=str, default=None, help="color theme(s), comma-separated")
    ap.add_argument("--mix", choices=colors.MIX_MODES, default=None, help="how to blend multiple colors")
    ap.add_argument("--list-colors", action="store_true", help="list color themes and exit")
    ap.add_argument("--resolution", choices=list(RESOLUTIONS) + ["native"], default="native")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--style", choices=["texture", "material"], default="texture")
    ap.add_argument("--model", choices=MODELS, default=None, help="lattice model: rfim | ea")
    ap.add_argument("--mode", choices=MODES, default=None, help="thermal | avalanche")
    ap.add_argument("--disorder", type=float, default=None, help="Δ of the quenched field")
    ap.add_argument("--correlation", type=float, default=None, help="correlation length ξ of the quenched field")
    ap.add_argument("--j0", type=float, default=None, help="mean ferromagnetic coupling J0 (ea only)")
    ap.add_argument("--j-std", type=float, default=None, help="σ of the bond disorder (ea only)")
    ap.add_argument("--temperature", type=float, default=None, help="T in units of J (thermal only)")
    ap.add_argument("--temp-gradient", type=float, default=None, help="relative T gradient across the frame")
    ap.add_argument("--focus", type=float, default=None, help="Gaussian external-field blob strength (composition)")
    ap.add_argument("--focus-radius", type=float, default=None, help="radius of the focus blob (frame fraction)")
    ap.add_argument("--focus-x", type=float, default=None, help="focus centre x (0-1)")
    ap.add_argument("--focus-y", type=float, default=None, help="focus centre y (0-1)")
    ap.add_argument("--field", type=float, default=None, help="uniform external field (thermal only)")
    ap.add_argument("--sweeps", type=int, default=None, help="Monte Carlo sweeps (thermal only)")
    ap.add_argument("--ramp-steps", type=int, default=None, help="field-ramp steps (avalanche only)")
    ap.add_argument("--target-m", type=float, default=None, help="target magnetization (avalanche only)")
    ap.add_argument("--nucleate", dest="nucleate", action="store_true", default=None, help="seed one up-spin at the centre (avalanche)")
    ap.add_argument("--no-nucleate", dest="nucleate", action="store_false", help="start from the uniform down state")
    ap.add_argument("--seed", type=int, default=None, help=f"random seed (default {DEFAULT_SEED}, or the seed of --from-state)")
    ap.add_argument("--seed-scan", type=int, default=0, help="try N seeds, score low-resolution previews and pick the best")
    ap.add_argument("--sim-scale", type=float, default=None, help="simulate at this fraction of the output size (default 0.6)")
    ap.add_argument("--from-state", type=str, default=None, help="render a cached state; preset, physics, look, colours and seed default to the saved run")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--bloom", type=float, default=None)
    ap.add_argument("--wall-width", type=float, default=None)
    ap.add_argument("--grain", type=float, default=None)
    ap.add_argument("--vignette", type=float, default=None)
    ap.add_argument("--no-dither", action="store_true", help="disable sub-LSB dithering")
    ap.add_argument("--out-dir", type=str, default=None, help="output root (default: ~/Pictures/isinglass)")
    ap.add_argument("--flat", action="store_true", help="write directly into --out-dir instead of a run folder")
    ap.add_argument("--name", type=str, default=None, help="explicit stem for --flat")
    ap.add_argument("--out", type=str, default=None, help="exact output file, bypassing the organised layout")
    ap.add_argument("--format", choices=output.FORMATS, default="png")
    ap.add_argument("--quality", type=int, default=92, help="WebP quality (1-100)")
    ap.add_argument("--force", action="store_true", help="overwrite existing files (--flat and --out refuse to otherwise)")
    ap.add_argument("--no-state", action="store_true", help="do not cache the spin state")
    ap.add_argument("--no-preview", action="store_true", help="do not write a WebP preview")
    ap.add_argument("--json", action="store_true", help="print the run metadata as JSON")
    ap.add_argument("--cpu", action="store_true", help="force CPU instead of GPU")
    args = ap.parse_args(argv)

    if args.list_colors:
        _list_colors()
        return 0
    if args.list_presets:
        _list_presets()
        return 0

    if (args.width is None) != (args.height is None):
        ap.error("--width and --height must be given together")
    if args.width is not None and min(args.width, args.height) < 1:
        ap.error("--width and --height must be positive")
    if not 1 <= args.quality <= 100:
        ap.error("--quality must be between 1 and 100")

    from_state = Path(args.from_state).expanduser() if args.from_state else None
    state: tuple[torch.Tensor, torch.Tensor] | None = None
    saved: dict = {}
    if from_state:
        if not from_state.exists():
            ap.error(f"state file not found: {from_state}")
        if args.seed_scan:
            ap.error("--seed-scan cannot be combined with --from-state")
        if args.style == "material":
            ap.error("--style material does not use a spin state; drop --from-state")
        clash = [f for f in PHYSICS_FLAGS if getattr(args, f) is not None]
        if clash:
            flags = ", ".join("--" + f.replace("_", "-") for f in clash)
            ap.error(f"{flags} cannot be combined with --from-state: the state is already simulated")
        try:
            s, activity, saved = output.load_state(from_state)
        except ValueError as exc:
            ap.error(str(exc))
        state = (s, activity)

    pname = args.preset or saved.get("preset") or presets.DEFAULT_PRESET
    try:
        p = presets.get_preset(pname)
    except ValueError as exc:
        # The saved run carries its own parameters, so it survives the removal
        # of its preset; a name typed by the user does not get that leniency.
        if args.preset or not saved:
            ap.error(str(exc))
        p = {}
    if saved and not args.preset:
        # Re-render the saved look; an explicit --preset swaps in its own.
        p = {**p, **saved.get("look", {})}
        if saved.get("mix"):
            p["mix"] = saved["mix"]

    model_name = args.model or saved.get("model") or p.get("model", "rfim")
    if model_name not in MODELS:
        ap.error(f"unknown model: {model_name}")
    mode = args.mode or saved.get("mode") or p.get("mode", "thermal")
    if mode not in MODES:
        ap.error(f"unknown mode: {mode}")
    if model_name == "ea" and mode == "avalanche":
        ap.error("--mode avalanche is only valid for --model rfim")

    def pick(field: str, default):
        value = getattr(args, field, None)
        return default if value is None else value

    phys = {
        "disorder": pick("disorder", float(p.get("disorder", 0.0))),
        "correlation": pick("correlation", float(p.get("correlation", 0.0))),
        "temperature": pick("temperature", float(p.get("temperature", 2.0))),
        "temp_gradient": pick("temp_gradient", float(p.get("temp_gradient", 0.0))),
        "focus": pick("focus", float(p.get("focus", 0.0))),
        "focus_radius": pick("focus_radius", float(p.get("focus_radius", 0.26))),
        "focus_x": pick("focus_x", float(p.get("focus_x", 0.5))),
        "focus_y": pick("focus_y", float(p.get("focus_y", 0.5))),
        "field": pick("field", float(p.get("field", 0.0))),
        "j0": pick("j0", float(p.get("j0", 1.0))),
        "j_sigma": pick("j_std", float(p.get("j_std", 1.0))),
        "sweeps": pick("sweeps", int(p.get("sweeps", 1200))),
        "ramp_steps": pick("ramp_steps", int(p.get("ramp_steps", 256))),
        "target_m": pick("target_m", float(p.get("target_m", 0.0))),
        "nucleate": pick("nucleate", bool(p.get("nucleate", False))),
    }
    # What was simulated is a fact of the state, whatever preset styles it.
    phys.update(saved.get("physics", {}))
    look = {
        "exposure": pick("exposure", float(p.get("exposure", 1.0))),
        "bloom": pick("bloom", float(p.get("bloom", 0.4))),
        "wall_width": pick("wall_width", float(p.get("wall_width", 1.1))),
        "grain": pick("grain", float(p.get("grain", 0.006))),
        "vignette": pick("vignette", float(p.get("vignette", 0.32))),
    }
    sim_scale = pick("sim_scale", float(p.get("sim_scale", 0.6)))
    if not 0.05 <= sim_scale <= 1.0:
        ap.error("--sim-scale must be between 0.05 and 1.0")

    if args.style == "texture" and not from_state:
        try:
            _validate_physics(model_name, mode, phys)
        except ValueError as exc:
            ap.error(str(exc))

    if args.colors:
        color_names = [n.strip() for n in args.colors.split(",") if n.strip()]
    elif saved.get("colors") and not args.preset:
        color_names = list(saved["colors"])
    else:
        color_names = [p.get("colors", "ossidiana")]
    themes = colors.load_themes()
    unknown = [n for n in color_names if n not in themes]
    if unknown or not color_names:
        ap.error(
            f"unknown colour theme: {', '.join(unknown) or repr(args.colors)}. "
            f"Available: {', '.join(sorted(themes))}"
        )
    mix_mode = args.mix or p.get("mix", "clouds")

    W, H = resolve_resolution(args.resolution, args.width, args.height)
    out_root = Path(args.out_dir).expanduser() if args.out_dir else default_output_dir()

    exact: Path | None = None
    if args.out:
        candidate = Path(args.out).expanduser()
        if candidate.is_dir() or str(args.out).endswith(("/", "\\")):
            out_root = candidate
        else:
            exact = candidate
            out_root = candidate.parent
            suffix = candidate.suffix.lower().lstrip(".")
            if suffix in output.FORMATS:
                args.format = suffix
            elif candidate.suffix.lower() in Image.registered_extensions():
                ap.error(f"--out: cannot write .{suffix}, use {' or '.join('.' + f for f in output.FORMATS)}")

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    def palette_factory(shape: tuple[int, int], seed: int) -> colors.Palette:
        return colors.resolve_palette(color_names, shape, mix_mode, seed, device)

    render_kwargs = {
        "exposure": look["exposure"],
        "bloom": look["bloom"],
        "wall_width": look["wall_width"],
        "grain": look["grain"],
        "vignette": look["vignette"],
        "focus_center": (phys["focus_x"], phys["focus_y"]),
        "focus_radius": phys["focus_radius"],
        "focus_strength": phys["focus"],
        "dither": not args.no_dither,
        "clean": model_name == "rfim" and mode == "thermal",
    }

    seed = args.seed if args.seed is not None else int(saved.get("seed", DEFAULT_SEED))
    now = datetime.now().astimezone()
    keep_state = args.style == "texture" and not from_state and not args.no_state

    def plan(seed: int) -> output.RunPaths:
        """Output paths for ``seed``; refuses to overwrite files without --force."""
        paths = output.build_paths(
            out_root,
            preset=pname,
            colors=",".join(color_names),
            width=W,
            height=H,
            seed=seed,
            fmt=args.format,
            flat=args.flat,
            name=args.name,
            exact=exact,
            when=now,
            force=args.force,
        )
        if not keep_state:
            paths.state = None
        if args.no_preview:
            paths.preview = None
        if (paths.flat or paths.exact) and not args.force:
            for path in (paths.image, paths.meta, paths.state, paths.preview):
                if path is not None and path.exists():
                    ap.error(f"{path} already exists; pass --force to overwrite")
        return paths

    # Planned before the work, so a name clash does not cost a simulation. A
    # seed scan plans again once the winner, and so the file name, is known.
    paths = plan(seed)
    t0 = time.perf_counter()

    if args.style == "material":
        pal = palette_factory((H, W), seed)
        t1 = time.perf_counter()
        img, metrics = render.render_material(
            pal,
            seed=seed,
            exposure=look["exposure"],
            bloom=look["bloom"],
            grain=look["grain"],
            vignette=look["vignette"],
        )
        s = activity = None
        sim_time = 0.0
        label = f"material · {','.join(color_names)}"
    else:
        if state is not None:
            s, activity = (t.to(device) for t in state)
            sim_w, sim_h = int(s.shape[1]), int(s.shape[0])
            sim_time = 0.0
            label = f"state · {from_state.name}"
        else:
            # Even sides: the periodic checkerboard needs them.
            sim_w = max(32, 2 * round(W * sim_scale / 2))
            sim_h = max(32, 2 * round(H * sim_scale / 2))
            if args.seed_scan > 1:
                seed = _seed_scan(
                    count=args.seed_scan,
                    preset_name=pname,
                    model_name=model_name,
                    mode=mode,
                    phys=phys,
                    palette_factory=palette_factory,
                    sim_size=(sim_h, sim_w),
                    out_size=(H, W),
                    render_kwargs=render_kwargs,
                    out_root=out_root,
                    device=device,
                    base_seed=seed,
                )
                paths = plan(seed)
            t1 = time.perf_counter()
            s, activity = _simulate((sim_h, sim_w), model_name, mode, phys, seed, device)
            sim_time = time.perf_counter() - t1
            label = f"{pname} · {model_name}/{mode}"

        if args.style == "texture":
            pal = palette_factory((H, W), seed)
            t1 = time.perf_counter()
            img, metrics = render.render_texture(s, activity, pal, seed=seed, **render_kwargs)

    render_time = time.perf_counter() - t1 if args.style == "texture" else 0.0
    total = time.perf_counter() - t0
    sim_h = int(s.shape[0]) if s is not None else H
    sim_w = int(s.shape[1]) if s is not None else W
    m = float(s.mean()) if s is not None else 0.0

    meta = {
        "schema": 1,
        "app": "isinglass",
        "version": __version__,
        "commit": _git_commit(),
        "created": now.isoformat(timespec="seconds"),
        "command": shlex.join(["isinglass", *(argv if argv is not None else sys.argv[1:])]),
        "preset": pname,
        "style": args.style,
        "model": model_name,
        "mode": mode,
        "colors": color_names,
        "mix": mix_mode,
        "seed": seed,
        "width": W,
        "height": H,
        "sim_width": sim_w,
        "sim_height": sim_h,
        "sim_scale": saved.get("sim_scale", 1.0) if from_state else sim_scale,
        "physics": phys,
        "look": look,
        "device": str(device),
        "torch": str(torch.__version__),
        "timing_s": {"sim": round(sim_time, 3), "render": round(render_time, 3), "total": round(total, 3)},
        "metrics": {k: round(float(v), 5) for k, v in metrics.items()},
        "magnetization": round(m, 5),
        "state_input": str(from_state) if from_state else None,
    }

    meta = output.save_run(
        img,
        meta,
        paths,
        fmt=args.format,
        quality=args.quality,
        s=s if keep_state else None,
        activity=activity if keep_state else None,
    )

    if args.json:
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return 0

    print(f"✓ {paths.image}")
    print(
        f"  {label} · {','.join(color_names)} · {W}×{H} · seed {seed} "
        f"· sim {sim_w}×{sim_h} · {total:.1f}s"
    )
    print(f"  walls {meta['metrics']['wall_density']:.3f} · L {meta['metrics']['L_mean']:.2f} · <m> {m:+.3f}")
    if paths.preview is not None:
        print(f"  preview → {paths.preview}")
    if not paths.exact and not paths.flat:
        print(f"  latest  → {out_root / 'latest' / (output.slug(pname) + paths.image.suffix)}")
    return 0
