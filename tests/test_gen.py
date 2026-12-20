from pathlib import Path
from typing import Any

import numpy as np
import pysptk
import pyworld
from nnmnkwii.frontend import merlin as fe
from nnmnkwii.io import hts
from nnmnkwii.preprocessing.f0 import interp1d
from scipy.io import wavfile

from nnsvs.gen import correct_vuv_by_phone, gen_spsvs_static_features


def _extract_static_feats(wav: np.ndarray, sr: int) -> tuple[np.ndarray, list[int]]:

    f0, timeaxis = pyworld.dio(wav, sr, frame_period=5)  # ty: ignore[missing-attribute]  # untyped C extension
    spectrogram = pyworld.cheaptrick(wav, f0, timeaxis, sr)  # ty: ignore[missing-attribute]  # untyped C extension
    aperiodicity = pyworld.d4c(wav, f0, timeaxis, sr)  # ty: ignore[missing-attribute]  # untyped C extension

    mgc = pysptk.sp2mc(spectrogram, order=59, alpha=pysptk.util.mcepalpha(sr))
    f0 = f0[:, None]
    lf0 = f0.copy()
    nonzero_indices = np.nonzero(f0)
    lf0[nonzero_indices] = np.log(f0[nonzero_indices])
    vuv = (lf0 != 0).astype(np.float32)
    lf0 = interp1d(lf0, kind="slinear")
    bap = pyworld.code_aperiodicity(aperiodicity, sr)  # ty: ignore[missing-attribute]  # untyped C extension

    feats = np.hstack((mgc, lf0, vuv, bap)).astype(np.float32)
    stream_sizes = [mgc.shape[1], lf0.shape[1], vuv.shape[1], bap.shape[1]]

    return feats, stream_sizes


def test_gen_spsvs_static_features() -> None:
    wav_path = Path(__file__).parent / "data" / "nitech_jp_song070_f001_004.wav"
    lab_path = Path(__file__).parent / "data" / "nitech_jp_song070_f001_004.lab"

    binary_dict, numeric_dict = hts.load_question_set(
        Path(__file__).parent / "data" / "jp_test.hed"
    )

    labels = hts.load(lab_path)
    sr, wav = wavfile.read(wav_path)
    wav = wav.astype(np.float64)
    assert sr == 48000

    out_feats, stream_sizes = _extract_static_feats(wav, sr)
    has_dynamic_features = [False] * len(stream_sizes)
    pitch_idx = len(binary_dict) + 1

    params: dict[str, Any] = {
        "labels": labels,
        "acoustic_features": out_feats,
        "binary_dict": binary_dict,
        "numeric_dict": numeric_dict,
        "stream_sizes": stream_sizes,
        "has_dynamic_features": has_dynamic_features,
        "pitch_idx": pitch_idx,
        "relative_f0": False,
        "frame_period": 5,
        "force_fix_vuv": False,
    }

    mgc, lf0, vuv, bap = gen_spsvs_static_features(**params)
    assert mgc.shape[1] == 60
    assert lf0.shape[1] == 1
    assert vuv.shape[1] == 1
    assert bap.shape[1] == 5

    # w/o V/UV correction, vuv should't change
    out_vuv_idx = 61
    N = np.abs(vuv - out_feats[:, out_vuv_idx : out_vuv_idx + 1]).sum()
    assert int(N) == 0


def test_correct_vuv_by_phone() -> None:
    wav_path = Path(__file__).parent / "data" / "nitech_jp_song070_f001_004.wav"
    lab_path = Path(__file__).parent / "data" / "nitech_jp_song070_f001_004.lab"

    binary_dict, numeric_dict = hts.load_question_set(
        Path(__file__).parent / "data" / "jp_test.hed"
    )

    labels = hts.load(lab_path)
    sr, wav = wavfile.read(wav_path)
    wav = wav.astype(np.float64)
    assert sr == 48000

    out_feats, stream_sizes = _extract_static_feats(wav, sr)
    has_dynamic_features = [False] * len(stream_sizes)
    pitch_idx = len(binary_dict) + 1

    linguistic_features = fe.linguistic_features(
        labels,
        binary_dict,
        numeric_dict,
        add_frame_features=True,
        subphone_features="coarse_coding",
    )

    params: dict[str, Any] = {
        "labels": labels,
        "acoustic_features": out_feats,
        "binary_dict": binary_dict,
        "numeric_dict": numeric_dict,
        "stream_sizes": stream_sizes,
        "has_dynamic_features": has_dynamic_features,
        "pitch_idx": pitch_idx,
        "relative_f0": False,
        "frame_period": 5,
    }

    out_vuv_idx = 61
    vuv = out_feats[:, out_vuv_idx : out_vuv_idx + 1]

    vuv_corrected = correct_vuv_by_phone(vuv, binary_dict, linguistic_features)
    # by correcting VUV should make a difference
    params_fix_vuv: dict[str, Any] = {**params, "force_fix_vuv": True}
    _, _, _vuv_fixed, _ = gen_spsvs_static_features(**params_fix_vuv)

    assert np.any(vuv_corrected != vuv)

    # 0: Rest 1: Voiced 2: Unvoiced
    rest_idx = 0
    voiced_idx = 1
    unvoiced_idx = 2
    assert np.all(vuv_corrected[linguistic_features[:, rest_idx] > 0] < 0.5)
    assert np.all(vuv_corrected[linguistic_features[:, voiced_idx] > 0] > 0.5)
    assert np.all(vuv_corrected[linguistic_features[:, unvoiced_idx] > 0] < 0.5)


def _jittery_src(T: int = 1000, D: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Return (static slow signal, slow signal + white jitter) of shape (T, D)."""
    rng = np.random.default_rng(0)
    t = np.arange(T)[:, None] * 0.005
    slow = np.sin(2 * np.pi * 2.0 * t) * np.ones((1, D)) + 1.0
    return slow, slow + 0.5 * rng.standard_normal((T, D))


def test_smooth_llsm_src_reduces_jitter() -> None:
    from nnsvs.gen import smooth_llsm_src

    slow, noisy = _jittery_src()
    out = smooth_llsm_src(noisy, 5, 10)
    assert out.shape == noisy.shape
    assert noisy is not out
    # frame-to-frame jitter is strongly reduced
    assert np.diff(out, axis=0).std() < 0.1 * np.diff(noisy, axis=0).std()
    # slow (2 Hz) component is preserved
    assert np.abs(out - slow).mean() < 0.5 * np.abs(noisy - slow).mean()
    # a stationary signal is kept as is
    const = np.full((1000, 3), 2.5)
    np.testing.assert_allclose(smooth_llsm_src(const, 5, 10), const, atol=1e-6)


def test_postprocess_acoustic_src_smoothing(monkeypatch: Any) -> None:  # noqa: ANN401
    from types import SimpleNamespace

    from nnsvs import gen

    _, noisy = _jittery_src(D=5)
    T = noisy.shape[0]
    mgc = np.zeros((T, 4), dtype=np.float32)
    lf0 = np.zeros((T, 1), dtype=np.float32)
    vuv = np.ones((T, 1), dtype=np.float32)

    monkeypatch.setattr(gen, "get_pitch_index", lambda *a, **k: 0)
    monkeypatch.setattr(gen, "get_static_stream_sizes", lambda *a, **k: [4, 1, 1, 5])
    monkeypatch.setattr(gen.fe, "linguistic_features", lambda *a, **k: None)
    monkeypatch.setattr(
        gen,
        "gen_spsvs_static_features",
        lambda **k: (mgc.copy(), lf0.copy(), vuv.copy(), noisy.copy()),
    )

    def run(cutoff: float | None, traj: bool = True) -> np.ndarray:
        outs = gen.postprocess_acoustic(
            device="cpu",
            duration_modified_labels=None,  # ty: ignore[invalid-argument-type]
            acoustic_features=np.zeros((T, 11), dtype=np.float32),
            binary_dict=None,  # ty: ignore[invalid-argument-type]
            numeric_dict=None,  # ty: ignore[invalid-argument-type]
            acoustic_config=SimpleNamespace(
                stream_sizes=[4, 1, 1, 5], has_dynamic_features=[], num_windows=1
            ),  # ty: ignore[invalid-argument-type]
            acoustic_out_static_scaler=None,  # ty: ignore[invalid-argument-type]
            feature_type="llsm",
            post_filter_type="none",
            trajectory_smoothing=traj,
            src_smoothing_cutoff=cutoff,
        )
        return outs[3]

    for traj in (True, False):
        # None: src is untouched
        np.testing.assert_array_equal(run(None, traj), noisy)
        out = run(10, traj)
        assert np.diff(out, axis=0).std() < 0.1 * np.diff(noisy, axis=0).std()
