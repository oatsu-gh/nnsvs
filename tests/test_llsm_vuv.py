from types import SimpleNamespace

import numpy as np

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
