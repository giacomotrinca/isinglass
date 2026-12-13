import json

import pytest
import torch

from isinglass import cli, output


def test_cli_flat_run(tmp_path):
    rc = cli.main(
        [
            "--cpu",
            "--preset",
            "ossidiana",
            "--width",
            "160",
            "--height",
            "90",
            "--sweeps",
            "3",
            "--sim-scale",
            "0.3",
            "--out-dir",
            str(tmp_path),
            "--flat",
            "--name",
            "smoke",
            "--no-state",
            "--no-preview",
            "--seed",
            "1",
        ]
    )
    assert rc == 0
    assert (tmp_path / "smoke.png").exists()
    meta = json.loads((tmp_path / "smoke.json").read_text())
    assert meta["app"] == "isinglass"
    assert meta["preset"] == "ossidiana"
    assert meta["seed"] == 1


def test_cli_json_output(tmp_path, capsys):
    rc = cli.main(
        [
            "--cpu",
            "--preset",
            "ossidiana",
            "--width",
            "96",
            "--height",
            "64",
            "--sweeps",
            "2",
            "--sim-scale",
            "0.4",
            "--out-dir",
            str(tmp_path),
            "--flat",
            "--name",
            "j",
            "--no-state",
            "--no-preview",
            "--json",
            "--seed",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["app"] == "isinglass"
    assert payload["width"] == 96


def test_cli_lists(capsys):
    assert cli.main(["--list-colors"]) == 0
    out = capsys.readouterr().out
    assert "ossidiana" in out
    assert cli.main(["--list-presets"]) == 0
    out = capsys.readouterr().out
    assert "ossidiana" in out


def _small(tmp_path, name, *extra):
    argv = ["--cpu", "--width", "96", "--height", "64", "--out-dir", str(tmp_path)]
    return cli.main([*argv, "--flat", "--name", name, "--no-preview", *extra])


def _meta(tmp_path, name):
    return json.loads((tmp_path / f"{name}.json").read_text())


def test_from_state_keeps_provenance_and_look(tmp_path):
    _small(tmp_path, "a", "--preset", "vetro", "--sweeps", "3", "--seed", "7", "--bloom", "0.1")
    _small(tmp_path, "b", "--from-state", str(tmp_path / "a.pt"))
    a, b = _meta(tmp_path, "a"), _meta(tmp_path, "b")
    for key in ("preset", "model", "mode", "seed", "physics", "look", "colors", "mix", "sim_scale"):
        assert b[key] == a[key], key
    # Same state, look and seed: the re-render is the same image.
    assert b["sha256"] == a["sha256"]


def test_from_state_overrides(tmp_path):
    _small(tmp_path, "a", "--preset", "vetro", "--sweeps", "3", "--seed", "7")
    state = str(tmp_path / "a.pt")
    _small(tmp_path, "b", "--from-state", state, "--colors", "lava", "--exposure", "1.3", "--seed", "9")
    b = _meta(tmp_path, "b")
    assert (b["colors"], b["look"]["exposure"], b["seed"]) == (["lava"], 1.3, 9)
    _small(tmp_path, "c", "--from-state", state, "--preset", "cenere")
    a, c = _meta(tmp_path, "a"), _meta(tmp_path, "c")
    assert c["colors"] == ["graphite"]
    assert c["look"]["exposure"] == 0.42
    assert (c["model"], c["physics"]) == ("ea", a["physics"])


def test_from_state_without_metadata(tmp_path):
    s = torch.ones((32, 48))
    output.save_state(s, torch.zeros_like(s), {}, tmp_path / "bare.pt")
    assert _small(tmp_path, "b", "--from-state", str(tmp_path / "bare.pt")) == 0
    assert _meta(tmp_path, "b")["preset"] == "ossidiana"


def test_seed_scan_scores_the_final_lattice_and_keeps_json_clean(tmp_path, capsys, monkeypatch):
    runs = []
    simulate = cli._simulate

    def spy(shape, model_name, mode, phys, seed, device):
        s, activity = simulate(shape, model_name, mode, phys, seed, device)
        runs.append((seed, s.clone()))
        return s, activity

    monkeypatch.setattr(cli, "_simulate", spy)
    monkeypatch.setattr(cli, "SCAN_WIDTH", 48)
    _small(tmp_path, "s", "--sweeps", "3", "--sim-scale", "0.8", "--seed-scan", "3", "--seed", "5", "--json")
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert "Seed scan" in captured.err
    assert [seed for seed, _ in runs[:3]] == [5, 6, 7]
    scanned = dict(runs[:3])
    assert torch.equal(scanned[payload["seed"]], runs[-1][1])


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--colors", "nope"], "unknown colour theme"),
        (["--colors", ","], "unknown colour theme"),
        (["--temperature", "0"], "--temperature"),
        (["--preset", "caos", "--ramp-steps", "0"], "--ramp-steps"),
        (["--preset", "caos", "--disorder", "0"], "--disorder"),
        (["--sweeps", "-1"], "--sweeps"),
        (["--width", "-5"], "positive"),
        (["--quality", "500"], "--quality"),
    ],
)
def test_bad_input_fails_before_simulating(tmp_path, capsys, monkeypatch, argv, message):
    monkeypatch.setattr(cli, "_simulate", lambda *a: pytest.fail("simulated"))
    with pytest.raises(SystemExit) as exc:
        _small(tmp_path, "x", *argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_width_needs_height(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--cpu", "--width", "800"])
    assert "together" in capsys.readouterr().err


@pytest.mark.parametrize("flag", [["--temperature", "2"], ["--nucleate"], ["--style", "material"]])
def test_from_state_rejects_flags_it_cannot_honour(tmp_path, capsys, flag):
    s = torch.ones((32, 48))
    output.save_state(s, torch.zeros_like(s), {}, tmp_path / "a.pt")
    with pytest.raises(SystemExit):
        _small(tmp_path, "b", "--from-state", str(tmp_path / "a.pt"), *flag)
    assert flag[0] in capsys.readouterr().err


@pytest.mark.parametrize("target", ["flat", "out"])
def test_refuses_to_overwrite_without_force(tmp_path, capsys, monkeypatch, target):
    where = ["--flat", "--name", "w", "--out-dir", str(tmp_path)]
    if target == "out":
        where = ["--out", str(tmp_path / "w.png")]
    argv = ["--cpu", "--width", "96", "--height", "64", "--sweeps", "2", *where]
    assert cli.main(argv) == 0
    before = (tmp_path / "w.png").read_bytes()
    with monkeypatch.context() as m:
        m.setattr(cli, "_simulate", lambda *a: pytest.fail("simulated"))
        with pytest.raises(SystemExit):
            cli.main([*argv, "--seed", "2"])
    assert "--force" in capsys.readouterr().err
    assert (tmp_path / "w.png").read_bytes() == before
    assert cli.main([*argv, "--seed", "2", "--force"]) == 0
    assert (tmp_path / "w.png").read_bytes() != before


def test_out_rejects_unsupported_image_formats(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["--cpu", "--out", str(tmp_path / "x.jpg")])
    assert ".jpg" in capsys.readouterr().err


def test_odd_output_sizes_simulate_an_even_lattice(tmp_path):
    argv = ["--cpu", "--width", "97", "--height", "65", "--sim-scale", "1.0", "--sweeps", "2"]
    assert cli.main([*argv, "--out", str(tmp_path / "odd.png")]) == 0
    meta = _meta(tmp_path, "odd")
    assert (meta["width"], meta["height"]) == (97, 65)
    assert meta["sim_width"] % 2 == 0 and meta["sim_height"] % 2 == 0
