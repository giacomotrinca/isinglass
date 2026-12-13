"""Organised, self-describing output.

Every run is a folder that contains the image, a preview, its metadata and
(optionally) the cached spin state.  A JSONL index and ``latest/`` symlinks make
the collection easy to browse and to feed into the seed-scan / gallery tools.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from ._paths import ensure_dir

FORMATS = ("png", "webp")
# Allowlisting one global needs torch >= 2.5; older versions still load new states.
_safe_globals = getattr(torch.serialization, "safe_globals", None)
_SAFE = re.compile(r"[^a-z0-9]+")


def slug(value: str) -> str:
    """Lowercase, ASCII-ish, path-safe token."""
    out = _SAFE.sub("-", value.strip().lower()).strip("-")
    return out or "untitled"


@dataclass
class RunPaths:
    root: Path
    run_dir: Path
    image: Path
    meta: Path
    state: Path | None
    preview: Path | None
    flat: bool = False
    exact: bool = False


def _stem(preset: str, colors: str, width: int, height: int, seed: int) -> str:
    return f"{slug(preset)}__{slug(colors)}__{width}x{height}__s{seed}"


def build_paths(
    root: Path,
    *,
    preset: str,
    colors: str,
    width: int,
    height: int,
    seed: int,
    fmt: str = "png",
    flat: bool = False,
    name: str | None = None,
    exact: Path | None = None,
    when: datetime | None = None,
    force: bool = False,
) -> RunPaths:
    """Resolve every path for one run without touching the filesystem."""
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"unsupported format: {fmt!r}")
    when = when or datetime.now()
    ext = fmt

    if exact is not None:
        image = Path(exact).expanduser()
        # Only strip a real image extension: "f.v1" and "f.v2" are two names.
        stem = image.stem if image.suffix.lower().lstrip(".") in FORMATS else image.name
        return RunPaths(
            root=image.parent,
            run_dir=image.parent,
            image=image,
            meta=image.with_name(f"{stem}.json"),
            state=image.with_name(f"{stem}.pt"),
            preview=image.with_name(f"{stem}.preview.webp"),
            exact=True,
        )

    root = Path(root).expanduser()
    if flat:
        stem = slug(name) if name else _stem(preset, colors, width, height, seed)
        image = root / f"{stem}.{ext}"
        return RunPaths(
            root=root,
            run_dir=root,
            image=image,
            meta=root / f"{stem}.json",
            state=root / f"{stem}.pt",
            preview=root / f"{stem}.preview.webp",
            flat=True,
        )

    day = root / when.strftime("%Y-%m-%d")
    stem = _stem(preset, colors, width, height, seed)
    if name:
        stem = slug(name)
    run_dir = day / f"{when.strftime('%H%M%S')}__{stem}"
    if run_dir.exists() and not force:
        n = 2
        while (day / f"{run_dir.name}-{n}").exists():
            n += 1
        run_dir = day / f"{run_dir.name}-{n}"
    return RunPaths(
        root=root,
        run_dir=run_dir,
        image=run_dir / f"image.{ext}",
        meta=run_dir / "meta.json",
        state=run_dir / "state.pt",
        preview=run_dir / "preview.webp",
    )


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_symlink(target: Path, link: Path) -> None:
    tmp = link.with_name(link.name + ".tmp")
    try:
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        tmp.symlink_to(target)
        os.replace(tmp, link)
    except OSError:
        # Filesystems without symlink support are fine: latest/ is a nicety.
        try:
            tmp.unlink()
        except OSError:
            pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_image(img: np.ndarray, path: Path, fmt: str, quality: int = 92) -> None:
    ensure_dir(path.parent)
    image = Image.fromarray(np.asarray(img, dtype=np.uint8), "RGB")
    tmp = path.with_name(path.name + ".tmp")
    if fmt == "webp":
        image.save(tmp, "WEBP", quality=quality, method=6)
    else:
        image.save(tmp, "PNG", compress_level=6)
    os.replace(tmp, path)


def save_state(s: torch.Tensor, activity: torch.Tensor, meta: dict, path: Path) -> None:
    ensure_dir(path.parent)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "s": s.detach().cpu(),
            "activity": activity.detach().cpu(),
            "meta": meta,
        },
        tmp,
    )
    os.replace(tmp, path)


def load_state(path: Path) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Load a cached state without executing anything it may contain.

    A pickle can run arbitrary code, and states are files people share, so only
    tensors and plain data are accepted. States written by 2.0.0 also hold a
    ``TorchVersion`` string, which is allowlisted.
    """
    allow = _safe_globals([torch.torch_version.TorchVersion]) if _safe_globals else nullcontext()
    try:
        with allow:
            data = torch.load(path, map_location="cpu", weights_only=True)
        return data["s"], data["activity"], data.get("meta", {})
    except (pickle.UnpicklingError, RuntimeError, EOFError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"not a readable Isinglass state: {path}") from exc


def save_preview(img: np.ndarray, path: Path, width: int = 480) -> None:
    if path is None:
        return
    ensure_dir(path.parent)
    image = Image.fromarray(np.asarray(img, dtype=np.uint8), "RGB")
    h = max(1, round(image.height * width / image.width))
    image = image.resize((width, h), Image.LANCZOS)
    tmp = path.with_name(path.name + ".tmp")
    image.save(tmp, "WEBP", quality=84, method=6)
    os.replace(tmp, path)


def write_meta(path: Path, meta: dict) -> None:
    ensure_dir(path.parent)
    payload = json.dumps(meta, indent=2, ensure_ascii=False) + "\n"
    _atomic_write(path, payload.encode("utf-8"))


def append_index(root: Path, meta: dict) -> None:
    ensure_dir(root)
    line = json.dumps(meta, ensure_ascii=False) + "\n"
    with (root / "index.jsonl").open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def update_latest(root: Path, preset: str, colors: str, image: Path) -> None:
    latest = ensure_dir(Path(root) / "latest")
    target = os.path.relpath(image, latest)
    suffix = image.suffix
    for name in (f"{slug(preset)}{suffix}", f"{slug(preset)}__{slug(colors)}{suffix}"):
        _atomic_symlink(Path(target), latest / name)


def save_run(
    img: np.ndarray,
    meta: dict,
    paths: RunPaths,
    *,
    fmt: str,
    quality: int = 92,
    s: torch.Tensor | None = None,
    activity: torch.Tensor | None = None,
    preview_width: int = 480,
) -> dict:
    """Write image, state, preview, metadata, index and latest link."""
    ensure_dir(paths.run_dir)
    save_image(img, paths.image, fmt, quality=quality)
    if s is not None and activity is not None and paths.state is not None:
        save_state(s, activity, meta, paths.state)
        meta["state"] = str(paths.state.relative_to(paths.root)) if paths.state.is_relative_to(paths.root) else str(paths.state)
    if paths.preview is not None:
        save_preview(img, paths.preview, width=preview_width)
        meta["preview"] = str(paths.preview.relative_to(paths.root)) if paths.preview.is_relative_to(paths.root) else str(paths.preview)

    meta["image"] = str(paths.image.relative_to(paths.root)) if paths.image.is_relative_to(paths.root) else str(paths.image)
    meta["sha256"] = sha256_file(paths.image)
    write_meta(paths.meta, meta)
    append_index(paths.root, meta)
    if not paths.exact and not paths.flat:
        update_latest(paths.root, meta["preset"], ",".join(meta["colors"]), paths.image)
    return meta


def contact_sheet(
    items: list[tuple[Path, str]],
    out: Path,
    *,
    cols: int = 4,
    thumb_w: int = 320,
    pad: int = 8,
    label_h: int = 22,
) -> Path:
    """Grid of labelled thumbnails (used by ``--seed-scan``)."""
    if not items:
        raise ValueError("contact sheet needs at least one image")
    thumbs: list[tuple[Image.Image, str]] = []
    for path, label in items:
        im = Image.open(path).convert("RGB")
        h = max(1, round(im.height * thumb_w / im.width))
        thumbs.append((im.resize((thumb_w, h), Image.LANCZOS), label))

    tw, th = thumbs[0][0].size
    rows = (len(thumbs) + cols - 1) // cols
    cell_h = th + label_h
    W = cols * tw + (cols + 1) * pad
    H = rows * cell_h + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), (10, 10, 14))
    draw = ImageDraw.Draw(sheet)
    for i, (im, label) in enumerate(thumbs):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (cell_h + pad)
        sheet.paste(im, (x, y))
        draw.text((x + 2, y + th + 4), label, fill=(210, 210, 220))
    ensure_dir(out.parent)
    tmp = out.with_name(out.name + ".tmp")
    sheet.save(tmp, "WEBP", quality=88, method=6)
    os.replace(tmp, out)
    return out
