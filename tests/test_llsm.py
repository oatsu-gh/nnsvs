from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("pyllsm2")

from nnsvs import llsm

DATA = Path(__file__).parent / "data"
UTT = "nitech_jp_song070_f001_007"
FS = 48000
HOP = 240
NUM_LABELS = 10  # first ~4.2 s


@pytest.fixture(scope="module")
def excerpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Short wav + aligned label excerpt in a data-source layout."""
    root = tmp_path_factory.mktemp("llsm_data")
    lines = (DATA / "label_phone_align" / f"{UTT}.lab").read_text().splitlines()
    lines = lines[:NUM_LABELS]
    end = int(lines[-1].split()[1]) * FS // 10_000_000
    x, fs = sf.read(DATA / "wav" / f"{UTT}.wav")
    assert fs == FS
    (root / "wav").mkdir()
    (root / "label").mkdir()
    sf.write(root / "wav" / f"{UTT}.wav", x[:end], FS, subtype="DOUBLE")
    (root / "label" / f"{UTT}.lab").write_text("\n".join(lines) + "\n")
    (root / "utt_list.txt").write_text(UTT + "\n")
    return root


@pytest.fixture(scope="module")
def analysed(excerpt: Path) -> tuple[np.ndarray, llsm.LLSMParams]:
    import pyworld

    x, _ = sf.read(excerpt / "wav" / f"{UTT}.wav")
    f0, _ = pyworld.harvest(x, FS, frame_period=5, f0_floor=100, f0_ceil=900)  # ty: ignore[missing-attribute]  # untyped C extension
    return f0, llsm.analyze(x, f0, FS)


def test_stream_layout() -> None:
    assert llsm.STREAM_SIZES == [60, 1, 1, 215]
    assert llsm.OUT_LF0_IDX == 60
    assert llsm.SRC_SLICES["eenv"].stop == llsm.SRC_DIM


def test_encode_decode_shapes(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    f0, p = analysed
    T = len(f0)
    assert len(p.f0) == T and p.vt.shape == (T, llsm.NFFT // 2 + 1)
    feats = llsm.encode_features(p, FS)
    assert feats.shape == (T, sum(llsm.STREAM_SIZES))
    assert np.isfinite(feats).all()
    d = llsm.decode(*llsm.split_features(feats), FS)
    assert d.psi.shape[1] == d.nhar.max()
    assert d.psd.shape == (T, 256) and d.eenv_ampl.shape == (T, 4, 4)
    np.testing.assert_array_equal(d.f0 > 0, p.f0 > 0)


def test_reencode_stability(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    _, p = analysed
    f1 = llsm.encode_features(p, FS)
    f2 = llsm.encode_features(llsm.decode(*llsm.split_features(f1), FS), FS)
    f3 = llsm.encode_features(llsm.decode(*llsm.split_features(f2), FS), FS)
    v = p.f0 > 0
    # hmc, lf0, vuv, rd and phase are exact
    np.testing.assert_allclose(f1[:, :63], f2[:, :63], atol=1e-6)
    ph = slice(62 + llsm.SRC_SLICES["phase"].start, 62 + llsm.SRC_SLICES["phase"].stop)
    np.testing.assert_allclose(f1[v, ph], f2[v, ph], atol=1e-6)
    # noise model: small resampling error, stable from the 2nd generation on
    psd = slice(62 + llsm.SRC_SLICES["psd"].start, 62 + llsm.SRC_SLICES["psd"].stop)
    assert np.abs(f1[:, psd] - f2[:, psd]).max() < 0.1
    # NOTE: decode adds the libllsm2 PSDRES bias, which re-encoding keeps in c0
    res0 = 62 + llsm.SRC_SLICES["psdres"].start
    bias_c0 = llsm.PSDRES_BIAS_DB * np.log(10) / 20  # c0 is log amplitude
    np.testing.assert_allclose(f3[:, res0] - f2[:, res0], bias_c0, atol=1e-3)
    f3[:, res0] = f2[:, res0]
    np.testing.assert_allclose(f2[:, 62:], f3[:, 62:], atol=0.05)


def test_eenv_edc_outliers(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    """edc ~0 frames give finite |z| <= EENV_MAX_DEPTH that does not spread."""
    _, p = analysed
    v = np.where(p.f0 > 0)[0]
    u = np.where(p.f0 <= 0)[0]
    edc = p.edc.copy()
    bad = v[[0, len(v) // 2, -1]]  # onset, middle, offset
    edc[bad[0]] = 0.0
    edc[bad[1:]] = 1e-20
    eenv = llsm.encode(replace(p, edc=edc), FS)[1][:, llsm.SRC_SLICES["eenv"]]
    n = llsm.EENV_CHANNELS * llsm.EENV_HARMONICS
    mag = np.hypot(eenv[:, :n], eenv[:, n:])
    assert np.isfinite(eenv).all() and mag.max() <= llsm.EENV_MAX_DEPTH + 1e-9
    assert (mag[bad[0]] == 0).all()
    # unvoiced frames only interpolate between voiced neighbours
    ref = llsm.encode(p, FS)[1][:, llsm.SRC_SLICES["eenv"]]
    assert np.abs(eenv[u] - ref[u]).max() <= 2 * llsm.EENV_MAX_DEPTH


def test_lf_table_accuracy() -> None:
    import pyllsm2

    fax = np.linspace(0, FS / 2, llsm.NFFT // 2 + 1)
    for rd, f0 in [(0.1, 120.0), (0.6, 250.0), (1.2, 440.0), (2.2, 700.0)]:
        f = np.maximum(fax, f0)
        g = pyllsm2.lfmodel_from_rd(rd, 1 / f0, 1.0)
        a = np.asarray(pyllsm2.lfmodel_spectrum(g, np.r_[f0, f]), dtype=float)
        exact = 20 * np.log10(a[1:] / (a[0] * f / f0)) + llsm.lip_db(f)
        table = llsm.source_lip_db(np.array([f0]), np.array([rd]), FS)[0]
        assert np.abs(exact - table).max() < 0.3


def test_synthesis(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    f0, p = analysed
    feats = llsm.encode_features(p, FS)
    y = llsm.synthesize_streams(*llsm.split_features(feats), FS, seed=0)
    assert len(y) == len(f0) * HOP
    assert np.isfinite(y).all() and 1e-3 < np.abs(y).max() < 10
    y2 = llsm.synthesize_streams(*llsm.split_features(feats), FS, seed=0)
    np.testing.assert_array_equal(y, y2)


def test_phase_metrics(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    _, p = analysed
    hmc, lf0, vuv, src = llsm.split_features(llsm.encode_features(p, FS))
    ref = llsm.decode(hmc, lf0, vuv, src, FS)
    r = llsm.phase_report(ref, src[:, llsm.SRC_SLICES["phase"]], FS)
    assert r["pred/harmonic_snr_db"] > 60 > r["lf/harmonic_snr_db"]
    assert r["pred/group_delay_dist"] < 1e-6 < r["lf/group_delay_dist"]
    assert r["pred/phase_dist_2_4k"] < 1e-6 < r["lf/phase_dist_2_4k"]
    assert r["pred/env_corr_2_4k"] >= r["lf/env_corr_2_4k"]
    assert abs(r["pred/f2f_circvar_ratio"] - 1) < 1e-6


def test_psdres_metrics(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    _, p = analysed
    res = llsm.encode(p, FS)[1][:, llsm.SRC_SLICES["psdres"]]
    r = llsm.psdres_report(res, res, FS)
    assert abs(r["pred/var_ratio"] - 1) < 1e-6 and r["pred/wasserstein_db"] < 1e-6
    assert r["mean/var_ratio"] < 1e-6
    assert r["mean/acf_dist"] > r["pred/acf_dist"]
    assert r["mean/ms_dist_db"] > r["pred/ms_dist_db"]
    assert r["mean/corr_frobenius"] > r["pred/corr_frobenius"]


def test_psdres_stats(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    from scipy.ndimage import uniform_filter1d

    _, p = analysed
    assert llsm.stream_sizes(True) == [60, 1, 1, 215 + llsm.PSDRES_STAT_DIM]
    feats = llsm.encode_features(p, FS, psdres_stats=True)
    assert feats.shape[1] == sum(llsm.stream_sizes(True)) and np.isfinite(feats).all()
    streams = llsm.split_features(feats)
    src = streams[3]
    base = llsm.decode(*llsm.split_features(llsm.encode_features(p, FS)), FS)
    off = llsm.decode(*streams, FS, psdres_sampling=False)
    np.testing.assert_array_equal(off.psdres, base.psdres)
    a, b = (llsm.decode(*streams, FS, seed=s).psdres for s in (1, 1))
    np.testing.assert_array_equal(a, b)
    assert a is not None and off.psdres is not None
    assert not np.allclose(a, off.psdres)
    # oracle: smoothed PSDRES + fluctuation sampled from the reference statistics
    res = src[:, llsm.SRC_SLICES["psdres"]]
    smooth = uniform_filter1d(res, llsm.PSDRES_MEAN_WIN, axis=0, mode="nearest")
    r = llsm.psdres_report(res, smooth, FS, src[:, llsm.SRC_DIM :])
    assert r["pred/var_ratio"] < r["stoch/var_ratio"] < 1.5
    assert r["stoch/acf_dist"] < r["pred/acf_dist"]


def test_data_source(excerpt: Path) -> None:
    from nnmnkwii.io import hts

    from nnsvs.data import LLSMAcousticSource

    src = LLSMAcousticSource(
        excerpt / "utt_list.txt",
        excerpt / "wav",
        excerpt / "label",
        DATA / "test.hed",
        f0_floor=None,
        f0_ceil=None,
        correct_vuv=True,
    )
    wav_paths, label_paths = src.collect_files()
    feats, wave, _ = src.collect_features(wav_paths[0], label_paths[0])
    assert feats is not None and wave is not None
    num_frames = hts.load(label_paths[0]).num_frames(frame_shift=50000)
    assert feats.shape == (num_frames, sum(llsm.STREAM_SIZES))
    assert len(wave) == num_frames * HOP
    assert np.isfinite(feats).all()
    np.testing.assert_array_equal(np.unique(feats[:, 61]), [0, 1])
    # analysed with the (smoothed) target F0 -> phase / nhar survive decode-encode
    hmc, lf0, vuv, s = llsm.split_features(feats)
    h2, s2 = llsm.encode(llsm.decode(hmc, lf0, vuv, s, FS), FS)
    v = vuv[:, 0] > 0.5
    ph = llsm.SRC_SLICES["phase"]
    assert np.abs(s2[v, ph] - s[v, ph]).max() < 1e-3
    assert np.abs(h2[v] - hmc[v]).max() < 1e-3


def test_refine_f0(excerpt: Path, analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    f0, p = analysed
    x, _ = sf.read(excerpt / "wav" / f"{UTT}.wav")
    fr = llsm.refine_f0(x, f0, FS)
    np.testing.assert_allclose(fr, p.f0, rtol=1e-6)
    np.testing.assert_array_equal(fr > 0, f0 > 0)
    q = llsm.analyze(x, fr, FS, refine=False)
    np.testing.assert_allclose(q.f0, p.f0, rtol=1e-6)
    np.testing.assert_array_equal(q.nhar, p.nhar)


def test_predict_waveform(analysed: tuple[np.ndarray, llsm.LLSMParams]) -> None:
    from nnsvs.gen import predict_waveform

    _, p = analysed
    streams = llsm.split_features(llsm.encode_features(p, FS))
    wav = predict_waveform(
        "cpu", streams, feature_type="llsm", vocoder_type="llsm", vuv_threshold=0.5
    )
    assert len(wav) == len(p.f0) * HOP and np.isfinite(wav).all()
    with pytest.raises(ValueError):
        predict_waveform("cpu", streams, feature_type="llsm", vocoder_type="world")


def test_encode_phase_all_unvoiced() -> None:
    """All-unvoiced utterances give psi with no harmonic columns."""
    from nnsvs.llsm import NUM_PHASE_HARMONICS, encode_phase

    t = 5
    out = encode_phase(np.zeros((t, 0)), np.zeros(t, int), np.zeros(t, bool))
    assert out.shape == (t, 2 * (NUM_PHASE_HARMONICS - 1))
    assert np.isfinite(out).all()


def test_encode_all_unvoiced() -> None:
    """encode works on an utterance with no voiced frames."""
    from nnsvs import llsm

    fs = 48000
    x = np.random.default_rng(0).standard_normal(fs // 4) * 0.01
    t = len(x) // llsm._hop(fs, 5) + 1
    p = llsm.analyze(x, np.zeros(t), fs, 5, refine=False)
    hmc, src = llsm.encode(p, fs)
    assert np.isfinite(hmc).all() and np.isfinite(src).all()
    assert src.shape[1] == llsm.stream_sizes()[3]
