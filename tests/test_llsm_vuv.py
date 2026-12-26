from types import SimpleNamespace

import numpy as np
import pytest

from nnsvs import llsm


def test_outlier_only_changes_outliers() -> None:
    f0 = np.r_[0, 0, np.full(20, 200.0), 0, np.full(5, 300.0), 0]
    f0[10] = 400.0  # octave jump
    f0[15] *= 2 ** (50 / 1200)  # 50 cent: kept
    out, n = llsm.suppress_f0_outliers(f0, 7, 100)
    assert n == 1
    assert out[10] == 200.0
    keep = np.arange(len(f0)) != 10
    assert np.array_equal(out[keep], f0[keep])  # bit-identical elsewhere


def test_outlier_short_run_untouched() -> None:
    f0 = np.array([0, 100, 400, 100, 0, 0], float)
    out, n = llsm.suppress_f0_outliers(f0, 7, 100)
    assert n == 0 and np.array_equal(out, f0)


def test_outlier_edge_window_shrinks() -> None:
    f0 = np.full(10, 200.0)
    f0[0] = 100.0
    out, n = llsm.suppress_f0_outliers(f0, 7, 100)
    assert n == 1 and out[0] == 200.0


def test_upper_vowel_forced_unvoiced() -> None:
    phones = np.array(["a", "a", "A", "A", "pau"], dtype=object)
    f0 = np.full(5, 200.0)
    hnr = np.full(5, 30.0)
    out = llsm.apply_vuv(f0, hnr, 5.0, phones)
    assert out.tolist() == [200, 200, 0, 0, 200]
    out = llsm.apply_vuv(f0, np.array([30, 1, 30, 30, 30.0]), 5.0, phones)
    assert out.tolist() == [200, 0, 0, 0, 200]


def test_voiced_phone_threshold() -> None:
    phones = np.array(["a", "n", "g", "s", "pau", "A", "a"], dtype=object)
    f0 = np.array([200, 200, 200, 200, 200, 200, 0], float)
    hnr = np.full(7, 3.0)
    assert not llsm.apply_vuv(f0, hnr, 10.0, phones).any()  # off by default
    out = llsm.apply_vuv(f0, hnr, 10.0, phones, 0.0)
    assert out.tolist() == [200, 200, 200, 0, 0, 0, 0]
    # never stricter than the common threshold
    out = llsm.apply_vuv(f0, hnr, 2.0, phones, 20.0)
    assert out.tolist() == [200, 200, 200, 200, 200, 0, 0]


def test_limit_f0_deviation() -> None:
    f0 = np.array([200, 100, 210, 200, 0], float)
    sure = np.array([True, False, False, True, True])
    out = llsm.limit_f0_deviation(f0, sure, 300)
    assert np.allclose(out, [200, 200, 210, 200, 0])  # only the octave error
    assert np.array_equal(llsm.limit_f0_deviation(f0, np.zeros(5, bool), 300), f0)


def test_fill_f0_dropouts() -> None:
    phones = np.array(["a", "a", "n", "s", "pau", "A"], dtype=object)
    f0 = np.array([200, 0, 0, 0, 0, 0], float)
    out, mask = llsm.fill_f0_dropouts(f0, np.full(6, 210.0), phones)
    assert out.tolist() == [200, 210, 210, 0, 0, 0]
    assert mask.tolist() == [False, True, True, False, False, False]


def test_core_mask() -> None:
    phones = np.array(["a"] * 10 + ["i"] * 6 + ["u"] * 7, dtype=object)
    core = llsm.core_mask(phones)
    assert core.sum() == 4 + 0 + 1
    assert core[3:7].all() and not core[10:16].any()


def test_fit_vuv_threshold() -> None:
    n = 2000
    phones = np.array(["a"] * n + ["s"] * n + ["pau"] * n, dtype=object)
    hnr = np.r_[np.linspace(0, 100, n), np.full(n, -10.0), np.full(n, -20.0)]
    voiced = np.ones(3 * n, bool)
    core = np.ones(3 * n, bool)
    th, rates = llsm.fit_vuv_threshold(hnr, voiced, phones, core, 99.5)
    assert abs(th - 0.5) < 0.1
    assert abs(rates["vowel"] - 99.5) < 0.1
    assert rates["unvoiced_consonant"] == 0 and rates["pau"] == 0


def test_fit_f0_margin() -> None:
    d = np.linspace(-5.2, 1.4, 10000)
    assert llsm.fit_f0_margin(d) == (7, 3)


def test_phones_per_frame() -> None:
    labels = SimpleNamespace(
        start_times=[0, 100000],
        end_times=[100000, 250000],
        contexts=["x^x-pau+a=b", "x^x-ky+a=b"],
    )

    ph = llsm.phones_per_frame(labels, 6, 5)
    assert ph.tolist() == ["pau", "pau", "k", "k", "k", "xx"]


def test_hnr_separates_harmonic_from_noise() -> None:
    import pytest

    pytest.importorskip("pyllsm2")
    fs, dur = 48000, 1.0
    t = np.arange(int(fs * dur)) / fs
    harm = sum(np.sin(2 * np.pi * 200 * k * t) / k for k in range(1, 15)) * 0.1
    rng = np.random.default_rng(0)
    x = np.r_[harm, rng.standard_normal(len(t)) * 0.05]
    n = len(x) // 240 + 1
    h = llsm.hnr_w4k(x, np.full(n, 200.0), fs)
    assert h[20:180].mean() > h[220:380].mean() + 10


def test_fit_without_voiced_vowel() -> None:
    phones = np.array(["a", "s"], dtype=object)
    th, rates = llsm.fit_vuv_threshold(
        np.zeros(2), np.zeros(2, bool), phones, np.ones(2, bool)
    )
    assert np.isnan(th) and np.isnan(rates["vowel"])
    assert llsm.fit_f0_margin(np.array([])) == (6, 2)


def test_fricative_tail_mask() -> None:
    phones = np.array(["a"] * 3 + ["sh"] * 10 + ["a"] * 3 + ["s"] * 4, dtype=object)
    m = llsm.fricative_tail_mask(phones)
    assert np.flatnonzero(m).tolist() == list(range(8, 12))  # 50-90 % of 10 frames


def test_fit_threshold_eer() -> None:
    rng = np.random.default_rng(0)
    n = 3000
    hnr = np.r_[rng.normal(30, 5, n), rng.normal(-5, 5, n)]
    phones = np.array(["a"] * n + ["s"] * n, dtype=object)
    voiced = np.r_[np.ones(n, bool), np.zeros(n, bool)]
    core = np.r_[np.ones(n, bool), np.zeros(n, bool)]
    fric = ~core
    th = llsm.fit_vuv_threshold_eer(hnr, voiced, phones, core, fric)
    assert 10 < th < 15  # between the groups (equal-std midpoint 12.5)
    assert np.isnan(llsm.fit_vuv_threshold_eer(hnr, voiced, phones, core, fric & False))
    rates = llsm.group_voiced_rates(hnr, voiced | fric, phones, th)
    assert rates["vowel"] > 95 and rates["unvoiced_consonant"] < 5


def test_fit_f0_margin_percentile() -> None:
    d = np.r_[np.linspace(-5, 2, 1000), -12.0, 8.0]
    assert llsm.fit_f0_margin(d) == (6, 3)
    assert llsm.fit_f0_margin(d, 0, 100) == (13, 9)


def test_eer_threshold_exact() -> None:
    pos = np.array([5.0, 6.0, 7.0, 8.0])
    neg = np.array([0.0, 1.0, 2.0, 4.0])
    assert llsm.eer_threshold(pos, neg) == 5.0
    # voiced = hnr >= th (same rule as group_voiced_rates): a tie counts as voiced
    assert llsm.eer_threshold(np.array([3.0, 3.0]), np.array([2.0, 2.0])) == 3.0


def test_eer_threshold_grid_resolution() -> None:
    rng = np.random.default_rng(1)
    pos = rng.normal(20, 3, 50000)
    neg = rng.normal(0, 3, 50000)
    assert abs(llsm.eer_threshold(pos, neg) - 10) < 0.3


def test_fit_vuv_params_method_alias() -> None:
    n = 1000
    phones = np.array(["a"] * n + ["s"] * n, dtype=object)
    hnr = np.r_[np.linspace(10, 40, n), np.linspace(-20, 5, n)]
    stats = [
        {
            "hnr": hnr,
            "voiced": np.ones(2 * n, bool),
            "phones": phones.astype(str),
            "core": np.ones(2 * n, bool),
            "fric": phones == "s",
            "semitones": np.zeros(10),
        }
    ]
    new = llsm.fit_vuv_params(stats, 99.5, "vowel_fric_err")
    old = llsm.fit_vuv_params(stats, 99.5, "fric_eer")  # old name
    assert (
        new["vuv_threshold_method"] == old["vuv_threshold_method"] == "vowel_fric_err"
    )
    assert new["vuv_hnr_threshold"] == old["vuv_hnr_threshold"]
    th = new["vuv_hnr_threshold"]
    assert isinstance(th, float) and 5 <= th <= 10


def test_vowel_holes_filled_only_inside_voiced_phones() -> None:
    ph = np.array(["s"] * 3 + ["a"] * 10 + ["m"] * 3 + ["i"] * 6 + ["pau"] * 3)
    f0 = np.full(len(ph), 200.0)
    f0[:3] = 0  # unvoiced consonant: no voiced neighbour on the left, kept
    f0[6:8] = 0  # 2-frame hole in /a/: filled
    f0[13:15] = 0  # hole in /m/ only (no vowel): kept
    f0[-3:] = 0  # pau: kept
    cand = f0.copy()
    cand[6] = 210.0
    out, n = llsm.fill_vowel_vuv_holes(f0, cand, ph, 3)
    assert n == 2 and out[6] == 210.0 and np.isclose(out[7], 200.0)
    assert (out[:3] == 0).all() and (out[13:15] == 0).all() and (out[-3:] == 0).all()
    # longer than max_frames: kept
    out, n = llsm.fill_vowel_vuv_holes(f0, cand, ph, 1)
    assert n == 0 and np.array_equal(out, f0)


def test_vowel_f0_gaps_log_interpolated() -> None:
    ph = np.array(["a"] * 10)
    f0 = np.r_[100.0, np.zeros(8), 400.0]
    out, gap = llsm.fill_vowel_f0_gaps(f0, ph, 8)
    assert gap.sum() == 8 and np.allclose(np.diff(np.log2(out)), 2 / 9)
    out, gap = llsm.fill_vowel_f0_gaps(f0, ph, 7)
    assert not gap.any() and np.array_equal(out, f0)


def test_encode_voiced_digital_silence() -> None:
    pytest.importorskip("pyllsm2")
    fs, n = 48000, 100
    t = np.arange(n * 240) / fs
    x = sum(np.sin(2 * np.pi * 300 * k * t) / k for k in range(1, 20)) * 0.1
    x[40 * 240 : 60 * 240] = 0
    p = llsm.analyze(x, np.full(n, 300.0), fs, refine=False)
    assert not np.isfinite(p.vt).all()  # the case under test
    hmc, src = llsm.encode(p, fs, True)
    assert np.isfinite(hmc).all()
    assert np.isfinite(src).all()
