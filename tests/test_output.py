import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from isinglass import output


def test_slug():
    assert output.slug("Ossidiana & Brace!") == "ossidiana-brace"
    assert output.slug("  ") == "untitled"


def test_build_paths_organized(tmp_path):
    when = datetime(2026, 12, 10, 14, 32, 5)
    p = output.build_paths(
        tmp_path,
        preset="ossidiana",
        colors="ossidiana",
        width=2560,
        height=1440,
        seed=1337,
        when=when,
    )
    assert p.run_dir == tmp_path / "2026-12-10" / "143205__ossidiana__ossidiana__2560x1440__s1337"
    assert p.image.name == "image.png"
    assert p.meta.name == "meta.json"
    assert p.state.name == "state.pt"


def test_build_paths_flat_and_exact(tmp_path):
    flat = output.build_paths(
        tmp_path,
        preset="ossidiana",
        colors="braci",
        width=100,
        height=50,
        seed=1,
        flat=True,
        name="my shot",
    )
    assert flat.image == tmp_path / "my-shot.png"
    exact = output.build_paths(
        tmp_path,
        preset="x",
        colors="y",
        width=1,
        height=1,
        seed=1,
        exact=tmp_path / "one.webp",
    )
    assert exact.image == tmp_path / "one.webp"
    assert exact.meta == tmp_path / "one.json"


def test_save_run_writes_everything(tmp_path, monkeypatch):
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[..., 0] = 80
    meta = {
        "schema": 1,
        "app": "isinglass",
        "preset": "ossidiana",
        "colors": ["ossidiana"],
        "seed": 1,
    }
    when = datetime(2026, 12, 10, 14, 32, 5)
    paths = output.build_paths(
        tmp_path, preset="ossidiana", colors="ossidiana", width=48, height=32, seed=1, when=when
    )
    s = torch.zeros((16, 24))
    act = torch.zeros((16, 24))
    meta = output.save_run(img, meta, paths, fmt="png", s=s, activity=act)
    assert paths.image.exists()
    assert paths.meta.exists()
    assert paths.state.exists()
    assert paths.preview.exists()
    assert (tmp_path / "index.jsonl").exists()
    assert (tmp_path / "latest" / "ossidiana.png").is_symlink()
    saved = json.loads(paths.meta.read_text())
    assert saved["app"] == "isinglass"
    assert saved["sha256"] == meta["sha256"]
    loaded = json.loads((tmp_path / "index.jsonl").read_text().splitlines()[0])
    assert loaded["image"] == meta["image"]


def test_collision_adds_suffix(tmp_path):
    when = datetime(2026, 12, 10, 14, 32, 5)
    p1 = output.build_paths(
        tmp_path, preset="a", colors="b", width=10, height=10, seed=1, when=when
    )
    p1.run_dir.mkdir(parents=True)
    p2 = output.build_paths(
        tmp_path, preset="a", colors="b", width=10, height=10, seed=1, when=when
    )
    assert p2.run_dir.name.endswith("-2")


def test_contact_sheet(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.png"
        output.save_image(np.full((20, 30, 3), i * 50, dtype=np.uint8), path, "png")
        paths.append((path, f"item {i}"))
    out = output.contact_sheet(paths, tmp_path / "sheet.webp", cols=2, thumb_w=80)
    assert out.exists()
    assert out.stat().st_size > 0


def test_exact_dotted_names_do_not_share_sidecars(tmp_path):
    def paths(name):
        return output.build_paths(
            tmp_path, preset="x", colors="y", width=1, height=1, seed=1, exact=tmp_path / name
        )

    assert paths("f.v1.png").meta.name == "f.v1.json"
    assert paths("f.v2.png").state.name == "f.v2.pt"
    assert paths("f.v3").preview.name == "f.v3.preview.webp"


def test_load_state_accepts_states_from_2_0_0(tmp_path):
    if not hasattr(torch.serialization, "safe_globals"):
        pytest.skip("needs torch >= 2.5")
    s = torch.ones((4, 4))
    output.save_state(s, s, {"torch": torch.__version__}, tmp_path / "old.pt")
    assert output.load_state(tmp_path / "old.pt")[2]["torch"] == str(torch.__version__)


def test_load_state_never_executes_code(tmp_path):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return (Path.touch, (marker,))

    s = torch.ones((4, 4))
    torch.save({"s": s, "activity": s, "meta": Payload()}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="not a readable"):
        output.load_state(tmp_path / "bad.pt")
    assert not marker.exists()
