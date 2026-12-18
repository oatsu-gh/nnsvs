from pathlib import Path

import numpy as np
import pytest

from nnsvs import label_refine as lr

CFG = lr.RefineConfig()
UNIT = CFG.unit  # 100 ns per frame


def make_label(segs: list[tuple[str, int]]) -> lr.Label:
    """Mono label from (phone, length in frames)."""
    starts, ends, t = [], [], 0
    for _, n in segs:
        starts.append(t * UNIT)
        ends.append((t + n) * UNIT)
        t += n
    return lr.Label(starts, ends, [p for p, _ in segs])


def voiced(n: int, *runs: tuple[int, int]) -> np.ndarray:
    v = np.full(n, -10.0)
    for s, e in runs:
        v[s:e] = 30.0
    return v


def run(
    label: lr.Label,
    hnr: np.ndarray,
    energy: np.ndarray | None = None,
    refine_v_pau: bool = False,
) -> dict:
    cfg = lr.RefineConfig(refine_v_pau=refine_v_pau)
    e = np.zeros(len(hnr)) if energy is None else energy
    return lr.refine_utterance(label, hnr, e, 0.0, cfg)


def test_vc_cv_move_to_switch() -> None:
    lab = make_label([("pau", 50), ("a", 50), ("k", 40), ("a", 60), ("pau", 50)])
    # voiced: a = 50..110 (V->C 10 frames late), a = 130.. (C->V 10 frames early)
    r = run(lab, voiced(250, (50, 110), (130, 200)))
    assert r["types"][2:4] == ["VC", "CV"]
    assert r["p1"][2] == 110 and r["p1"][3] == 130


def test_order_and_min_ratio() -> None:
    # consonant 100..120 (20 frames, >= 6 after shrink); switches at 110 / 114
    lab = make_label([("pau", 60), ("a", 40), ("s", 20), ("a", 80), ("pau", 60)])
    r = run(lab, voiced(260, (60, 110), (114, 200)))
    p = r["p1"]
    assert np.all(np.diff(p) >= 1)
    # original-based: >= ceil(0.3 * 20) even though a sequential update would allow 4
    assert p[3] - p[2] >= 6
    assert abs(p[2] - 110) + abs(p[3] - 114) == 2  # as close as the constraint allows


def test_growth_limit() -> None:
    # voiced ends 30 frames before the 20-frame consonant: >= 2x -> rejected
    lab = make_label([("pau", 60), ("a", 80), ("t", 20), ("a", 80), ("pau", 60)])
    hnr = voiced(300, (60, 110), (160, 240))
    r = run(lab, hnr)
    assert r["p1"][2] == r["p0"][2]
    assert r["unguarded"][2] == 110
    # 15 frames early: 35 < 40 frames -> accepted
    r = run(lab, voiced(300, (60, 125), (160, 240)))
    assert r["p1"][2] == 125


def test_v_pau_off_by_default() -> None:
    lab = make_label([("pau", 60), ("a", 80), ("pau", 60)])
    hnr = voiced(200, (60, 120))  # voiced ends 20 frames before pau
    assert run(lab, hnr)["types"][2] is None
    assert run(lab, hnr)["p1"][2] == 140
    r = run(lab, hnr, refine_v_pau=True)
    assert r["types"][2] == "VP" and r["p1"][2] == 120


def test_pau_vowel_needs_energy_rise() -> None:
    lab = make_label([("pau", 60), ("a", 80), ("pau", 60)])
    hnr = voiced(200, (70, 140))  # voiced from 70 (label: 60)
    assert run(lab, hnr)["p1"][1] == 60  # no energy rise: kept
    e = np.where(np.arange(200) >= 70, 0.0, -20.0)
    assert run(lab, hnr, e)["p1"][1] == 70


def test_other_boundaries_kept() -> None:
    # voiced consonant, devoiced vowel, cl, N
    segs = [("pau", 60), ("m", 20), ("a", 40), ("k", 20), ("U", 20), ("cl", 20)]
    segs += [("s", 20), ("a", 40), ("N", 30), ("pau", 60)]
    lab = make_label(segs)
    r = run(lab, voiced(330, (75, 95), (180, 200)))
    keep = [k for k, t in enumerate(r["types"]) if t is None]
    assert np.array_equal(r["p1"][keep], r["p0"][keep])
    types = [r["types"][k] for k in (1, 2, 3, 4, 7, 8)]
    assert types == [None, None, "VC", None, "CV", None]


def test_close_holes() -> None:
    v = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], bool)
    assert lr.close_holes(v, 3).tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0]


def test_label_roundtrip(tmp_path: Path) -> None:
    ctx = "p@xx^xx-pau+k=a_xx/A:xx"
    src = tmp_path / "a.lab"
    src.write_text(f"0 3000001 {ctx}\n3000001 4000000 k\n4000000 9000000 a\n")
    lab = lr.Label.load(src)
    assert lab.phones == ["pau", "k", "a"]
    p0 = lr.frame_boundaries(lab, CFG)
    p1 = p0.copy()
    p1[2] += 2
    out = lr.apply_boundaries(lab, p0, p1, CFG)
    out.save(tmp_path / "b.lab")
    rows = (tmp_path / "b.lab").read_text().splitlines()
    assert rows[0] == f"0 3000001 {ctx}"  # unmoved times are kept as they are
    assert rows[1:] == ["3000001 4100000 k", "4100000 9000000 a"]


def test_note_pitches_and_frames() -> None:
    texts = ["p@xx^xx-pau+k=a/E:xx]x", "a@pau^xx-k+a=x/E:A4]x", "x-a+x/E:Gb4]7^2", "k"]
    pitches = lr.note_pitches(texts)
    assert pitches.tolist() == [0, 69, 66, 0]
    lab = make_label([("pau", 2), ("k", 1), ("a", 3), ("k", 1)])
    assert lr.frame_notes(lab, pitches, CFG).tolist() == [0, 0, 69, 66, 66, 66, 0]


def test_limit_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lr, "available_memory_gb", lambda: 10.0)
    assert lr.limit_workers(8) == 3  # 3 GB per song
    assert lr.limit_workers(2) == 2
    monkeypatch.setattr(lr, "available_memory_gb", lambda: 1.0)
    assert lr.limit_workers(8) == 1
    monkeypatch.setattr(lr, "available_memory_gb", lambda: None)
    assert lr.limit_workers(8) == 8


def test_sync_label() -> None:
    orig = make_label([("pau", 10), ("k", 4), ("a", 10), ("pau", 6)])
    p0 = lr.frame_boundaries(orig, CFG)
    p1 = p0.copy()
    p1[1] += 2  # pau|k
    refined = lr.apply_boundaries(orig, p0, p1, CFG)
    # timelag-style subset (note onsets) and a line not in orig
    target = lr.Label([10 * UNIT, 0], [14 * UNIT, 5], ["k", "x"])
    out = lr.sync_label(orig, refined, target)
    assert out.starts == [12 * UNIT, 0] and out.ends == [14 * UNIT, 5]


def test_fit_config_chunked() -> None:
    assert not lr.FitConfig().chunked(True)
    assert lr.FitConfig(harvest_chunk="scan").chunked(True)
    assert not lr.FitConfig(harvest_chunk="scan").chunked(False)
    assert lr.FitConfig(harvest_chunk="all").chunked(False)
    with pytest.raises(ValueError):
        lr.FitConfig(harvest_chunk="x").chunked(True)


def test_harvest_chunked(monkeypatch: pytest.MonkeyPatch) -> None:
    import pyworld
    from scipy.signal import sawtooth

    monkeypatch.setattr(lr, "HARVEST_CHUNK_FRAMES", 300)
    monkeypatch.setattr(lr, "HARVEST_PAD_FRAMES", 40)
    fs = 16000
    t = np.arange(int(4.3 * fs)) / fs  # 861 frames: 300 + 300 + 261
    x = 0.3 * sawtooth(2 * np.pi * 220 * t)
    f0 = lr.harvest_chunked(x, fs, 5.0, 100, 400)
    ref, _ = pyworld.harvest(x, fs, frame_period=5.0, f0_floor=100, f0_ceil=400)  # ty: ignore[missing-attribute]  # untyped C extension
    assert len(f0) == len(ref)
    assert np.allclose(f0, ref, atol=0.01)


def test_frame_energy() -> None:
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(0)
    hop, n = 240, 13000  # > HNR_CHUNK_FRAMES: 3 chunks
    x = rng.standard_normal(n * hop) * 0.1
    w2 = np.hanning(lr.ENERGY_WIN) ** 2
    xp = np.pad(x**2, (lr.ENERGY_WIN // 2, lr.ENERGY_WIN + n * hop))
    ref = fftconvolve(xp, w2)[np.arange(n) * hop + lr.ENERGY_WIN - 1]
    assert np.allclose(
        lr.frame_energy(x, n, hop), 10 * np.log10(ref + 1e-20), atol=1e-6
    )
