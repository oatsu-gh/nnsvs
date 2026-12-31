"""LLSM (libllsm2) acoustic features for NNSVS.

Requires the optional dependency ``pyllsm2`` (GPL-3): ``pip install nnsvs[llsm]``.

Features: 4 streams in WORLD order ``[hmc (60), lf0 (1), vuv (1), src (215)]``.

- ``hmc``: full harmonic envelope ``H = VT + G(Rd) + lip`` (dB) as mel-cepstrum.
- ``lf0`` / ``vuv``: F0 refined by libllsm2 (``refine_f0``). For training data the
  (smoothed) target lf0 is also the analysis F0 (``refine=False``), so that hmc /
  phase / nhar match the F0 used at decoding.
- ``src``: ``[rd (1), phase (126), psd (40), psdres (16), eenv (32)]``.

``phase`` is (cos, sin) of the layer-1 source phase (VSPHSE, relative phase shift
form) for harmonics 2..64. Above harmonic 64, and where the predicted (cos, sin)
is too short, the LF-model phase of ``Rd`` is used instead.

Optional ``psdres_stats`` (18) is appended to ``src`` (``stream_sizes(True)``):
per-band local std and AR(2) reflection coefficients of the PSDRES fluctuation.
At decoding, a fluctuation is sampled from these statistics and added to the
(over-smoothed) predicted PSDRES. Decoding detects it from the ``src`` width.
"""

import ctypes
import ctypes.util
import dataclasses
import functools
import itertools
import logging
from typing import Any

import numpy as np
import pysptk

# Stream layout
HMC_ORDER = 59
PSD_ORDER = 39
PSDRES_ORDER = 15
NUM_PHASE_HARMONICS = 64  # harmonics 2..64 are predicted
EENV_CHANNELS = 4
EENV_HARMONICS = 4
SRC_SIZES = {
    "rd": 1,
    "phase": 2 * (NUM_PHASE_HARMONICS - 1),
    "psd": PSD_ORDER + 1,
    "psdres": PSDRES_ORDER + 1,
    "eenv": 2 * EENV_CHANNELS * EENV_HARMONICS,
}
SRC_DIM = sum(SRC_SIZES.values())
STREAM_SIZES = [HMC_ORDER + 1, 1, 1, SRC_DIM]
# PSDRES fluctuation statistics: (log std, k1, k2) per band
PSDRES_STAT_BANDS = 6  # BANDS + (16 kHz, Nyquist)
PSDRES_STAT_DIM = 3 * PSDRES_STAT_BANDS
PSDRES_MEAN_WIN = 21  # frames; local mean removed before the statistics
PSDRES_STAT_WIN = 41  # frames; window of the local (auto)covariances
PSDRES_MAX_REFL = 0.95
PSDRES_BAND_CORR = 0.4  # innovation correlation of adjacent bands (rho^|i - j|)
OUT_LF0_IDX = HMC_ORDER + 1

# Analysis / synthesis settings
NFFT = 2048
MAXNHAR = 400
LIP_RADIUS = 1.5
RD_RANGE = (0.02, 3.0)
EENV_MAX_DEPTH = 1.5
EDC_EPS = 1e-12  # edc at or below this -> no modulation (z = 0)
MIN_PHASE_NORM = 0.3
# libllsm2 subtracts LOG2IN(LOGRESBIAS) from PSDRES at synthesis (LOGRESBIAS = 0.375)
PSDRES_BIAS_DB = 0.375 / np.log(10) * 10
BANDS = ((0, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))


def _src_slices() -> dict[str, slice]:
    out, start = {}, 0
    for name, size in SRC_SIZES.items():
        out[name] = slice(start, start + size)
        start += size
    return out


SRC_SLICES = _src_slices()


def stream_sizes(psdres_stats: bool = False) -> list[int]:
    """[hmc, lf0, vuv, src] sizes; ``src`` grows by PSDRES_STAT_DIM with stats."""
    return [*STREAM_SIZES[:3], SRC_DIM + PSDRES_STAT_DIM * psdres_stats]


def import_pyllsm2() -> Any:  # noqa: ANN401  # optional module
    try:
        import pyllsm2
    except ImportError as e:
        raise ImportError(
            "feature_type 'llsm' requires pyllsm2 (GPL-3). "
            "Install it with `pip install nnsvs[llsm]`."
        ) from e
    return pyllsm2


@dataclasses.dataclass
class LLSMParams:
    """Frame-wise LLSM layer-1 parameters (frames on axis 0)."""

    f0: np.ndarray  # (T,), 0 for unvoiced frames
    rd: np.ndarray  # (T,)
    vt: np.ndarray  # (T, NFFT // 2 + 1) vocal-tract magnitude in dB
    psi: np.ndarray  # (T, W) source phase (RPS form, psi[:, 0] = 0)
    nhar: np.ndarray  # (T,) valid harmonics in psi
    psd: np.ndarray  # (T, npsd) noise PSD in dB
    psdres: np.ndarray | None  # (T, npsd) PSD residual in dB
    edc: np.ndarray  # (T, C)
    eenv_ampl: np.ndarray  # (T, C, E)
    eenv_phse: np.ndarray  # (T, C, E)


def srand(seed: int) -> None:
    """Seed libc ``rand`` used by libllsm2's noise generator."""
    for name in (ctypes.util.find_library("c"), "ucrtbase", "msvcrt"):
        if name is None:  # find_library("c") on Windows
            continue
        try:
            ctypes.CDLL(name).srand(ctypes.c_uint(seed))
            return
        except (OSError, AttributeError):
            continue


def _faxis(fs: int) -> np.ndarray:
    return np.linspace(0, fs / 2, NFFT // 2 + 1)


def _hop(fs: int, frame_period: float) -> int:
    hop = fs * frame_period / 1000
    if not float(hop).is_integer():
        raise ValueError(f"frame_period {frame_period} ms is not an integer hop")
    return int(hop)


def analysis_options(frame_period: float = 5, f0_refine: bool = True) -> Any:  # noqa: ANN401  # pyllsm2 type
    return import_pyllsm2().AnalysisOptions(
        maxnhar=MAXNHAR,
        thop=frame_period / 1000,
        f0_refine=int(f0_refine),
        lip_radius=LIP_RADIUS,
    )


def refine_f0(
    x: np.ndarray, f0: np.ndarray, fs: int, frame_period: float = 5
) -> np.ndarray:
    """libllsm2's F0 refinement (the ``f0_refine`` step of analyze), V/UV kept."""
    import_pyllsm2()
    from pyllsm2.raw import ffi, lib

    xf = np.ascontiguousarray(x, np.float32)
    f = np.array(f0, dtype=np.float32, copy=True)
    lib.llsm_refine_f0(
        ffi.from_buffer("FP_TYPE[]", xf),
        xf.size,
        float(fs),
        ffi.from_buffer("FP_TYPE[]", f),
        f.size,
        frame_period / 1000,
    )
    return f.astype(np.float64)


# ---------------------------------------------------------------- LF / lip tables
@functools.cache
def _lf_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """LF source tables on (log Rd, log h) and (log Rd, harmonic index).

    The LF spectrum normalised as in layer1.c only depends on Rd and h = f / f0.

    Returns:
        log Rd grid, log h grid, G in dB (Rd, h), RPS phase (Rd, MAXNHAR).
    """
    pyllsm2 = import_pyllsm2()
    log_rd = np.linspace(np.log(RD_RANGE[0]), np.log(RD_RANGE[1]), 512)
    log_h = np.linspace(0, np.log(2048), 4096)
    h = np.exp(log_h)
    k = np.arange(1, MAXNHAR + 1, dtype=np.float64)
    freq = np.concatenate([h, k]).astype(np.float32)  # f0 = 1 Hz
    g_db = np.empty((len(log_rd), len(h)))
    phase = np.empty((len(log_rd), MAXNHAR))
    for i, rd in enumerate(np.exp(log_rd)):
        model = pyllsm2.lfmodel_from_rd(float(rd), 1.0, 1.0)
        a, p = pyllsm2.lfmodel_spectrum(model, freq, return_phase=True)
        a = a.astype(np.float64)
        g = a[: len(h)] / (a[len(h)] * h)
        g_db[i] = 20 * np.log10(np.maximum(g, 1e-12))
        pk = p[len(h) :].astype(np.float64)
        phase[i] = np.angle(np.exp(1j * (pk - k * pk[0])))
    return log_rd, log_h, g_db, phase


def _rd_index(rd: np.ndarray, log_rd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.log(np.clip(rd, *RD_RANGE))
    pos = (x - log_rd[0]) / (log_rd[1] - log_rd[0])
    i = np.clip(np.floor(pos).astype(int), 0, len(log_rd) - 2)
    return i, (pos - i)[:, None]


def lip_db(freq: np.ndarray) -> np.ndarray:
    """Lip radiation magnitude (dB) as in libllsm2 layer1.c."""
    rr = 128.0 / 9.0 / np.pi**2
    lr = 8.0 * LIP_RADIUS / 100.0 / 3.0 / np.pi / 340.0
    w = 2 * np.pi * np.asarray(freq, np.float64)
    return 20 * np.log10(np.abs(1j * (w * lr * rr) / (rr + 1j * w * lr)) + 1e-30)


def source_lip_db(f0: np.ndarray, rd: np.ndarray, fs: int) -> np.ndarray:
    """20log10 G(f'; Rd, f0) + 20log10 |L(f')| with f' = max(f, f0), (T, nspec)."""
    log_rd, log_h, g_db, _ = _lf_tables()
    fax = _faxis(fs)
    f = np.maximum(fax[None, :], f0[:, None])
    pos = np.clip(np.log(f / f0[:, None]), 0, log_h[-1]) / (log_h[1] - log_h[0])
    j = np.minimum(np.floor(pos).astype(int), len(log_h) - 2)
    tj = pos - j
    i, ti = _rd_index(rd, log_rd)
    ii = i[:, None]
    g = (1 - ti) * ((1 - tj) * g_db[ii, j] + tj * g_db[ii, j + 1]) + ti * (
        (1 - tj) * g_db[ii + 1, j] + tj * g_db[ii + 1, j + 1]
    )
    return g + lip_db(f)


def lf_phase(
    f0: np.ndarray, rd: np.ndarray, nhar: np.ndarray, width: int
) -> np.ndarray:
    """LF source phase in RPS form (harmonic 1 -> 0), (T, width); 0 beyond nhar."""
    log_rd, _, _, phase = _lf_tables()
    i, t = _rd_index(rd, log_rd)
    z = (1 - t) * np.exp(1j * phase[i, :width]) + t * np.exp(1j * phase[i + 1, :width])
    out = np.angle(z)
    out[np.arange(width)[None, :] >= nhar[:, None]] = 0.0
    out[f0 <= 0] = 0.0
    return out


# ---------------------------------------------------------------- generic helpers
def interp_unvoiced(feat: np.ndarray, vuv: np.ndarray) -> np.ndarray:
    """Linear interpolation of each column over unvoiced frames (edge hold)."""
    out = feat.copy()
    v, u = np.where(vuv)[0], np.where(~vuv)[0]
    if len(v) == 0 or len(u) == 0:
        return out
    for d in range(feat.shape[1]):
        out[u, d] = np.interp(u, v, feat[v, d])
    return out


@functools.cache
def _interp_matrix(n_src: int, n_dst: int) -> np.ndarray:
    """(n_src, n_dst) matrix for linear interpolation between uniform 0..fnyq axes."""
    x_src, x_dst = np.linspace(0, 1, n_src), np.linspace(0, 1, n_dst)
    m = np.zeros((n_src, n_dst))
    for d in range(n_src):
        e = np.zeros(n_src)
        e[d] = 1.0
        m[d] = np.interp(x_dst, x_src, e)
    return m


def _resize(x: np.ndarray, n: int) -> np.ndarray:
    return x @ _interp_matrix(x.shape[1], n)


@functools.cache
def _mcep_matrices(order: int, fs: int, nspec: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear maps log power (nspec) <-> mel-cepstrum (order + 1).

    pysptk's sp2mc / mc2sp are linear in the log power spectrum; probing them once
    with unit vectors avoids per-frame Python calls.
    """
    alpha = pysptk.util.mcepalpha(fs)
    eye_s, eye_c = np.eye(nspec), np.eye(order + 1)
    to_mc = pysptk.sp2mc(np.exp(eye_s), order=order, alpha=alpha)
    fftlen = 2 * (nspec - 1)
    to_log = np.log(pysptk.mc2sp(eye_c, alpha=alpha, fftlen=fftlen))
    return to_mc, to_log


_DB2LOG = np.log(10) / 10


def db2mc(db: np.ndarray, order: int, fs: int) -> np.ndarray:
    """dB magnitude spectrum (T, nspec) -> mel-cepstrum of the power spectrum."""
    return (db * _DB2LOG) @ _mcep_matrices(order, fs, db.shape[1])[0]


def mc2db(mc: np.ndarray, fs: int, nspec: int = NFFT // 2 + 1) -> np.ndarray:
    return (mc @ _mcep_matrices(mc.shape[1] - 1, fs, nspec)[1]) / _DB2LOG


def wrap(p: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * p))


# ---------------------------------------------------------------- analysis
def analyze(
    x: np.ndarray,
    f0: np.ndarray,
    fs: int,
    frame_period: float = 5,
    refine: bool = True,
) -> LLSMParams:
    """Waveform + F0 (one value per frame) -> layer-1 parameters.

    With ``refine``, F0 is refined (``refine_f0``) before the analysis and
    ``LLSMParams.f0`` is the refined F0; otherwise ``f0`` is used as is.
    """
    pyllsm2 = import_pyllsm2()
    # NOTE: analyze() refines F0 in place -> pass a copy
    l0 = pyllsm2.analyze(
        analysis_options(frame_period, refine),
        np.asarray(x, np.float32),
        fs,
        np.array(f0, dtype=np.float32, copy=True),
    )
    try:
        l1 = l0.to_layer1(NFFT)
    finally:
        l0.close()
    try:
        l1.phasesync_rps(layer1_based=True)
        f0r = np.asarray(l1.f0, np.float64).copy()
        nhar = np.asarray(l1.vsphse_lengths).astype(int)
        nhar[f0r <= 0] = 0
        psi = np.asarray(l1.vsphse, np.float64).copy()
        psi[np.arange(psi.shape[1])[None, :] >= nhar[:, None]] = 0.0
        psdres = l1.psdres
        return LLSMParams(
            f0=f0r,
            rd=np.asarray(l1.rd, np.float64).copy(),
            vt=np.asarray(l1.vtmagn, np.float64).copy(),
            psi=psi,
            nhar=nhar,
            psd=np.asarray(l1.psd, np.float64),
            psdres=None if psdres is None else np.asarray(psdres, np.float64),
            edc=np.asarray(l1.edc, np.float64),
            eenv_ampl=np.asarray(l1.eenv_ampl, np.float64),
            eenv_phse=np.asarray(l1.eenv_phse, np.float64),
        )
    finally:
        l1.close()


# ---------------------------------------------------------------- encode / decode
def encode_phase(psi: np.ndarray, nhar: np.ndarray, vuv: np.ndarray) -> np.ndarray:
    """(cos, sin) of harmonics 2..K, 0 phase beyond nhar, interpolated over unvoiced."""
    k = NUM_PHASE_HARMONICS
    d = np.zeros((len(psi), k - 1))
    w = min(k, psi.shape[1])
    if w > 1:  # psi may have no harmonic columns (all-unvoiced utterance)
        d[:, : w - 1] = psi[:, 1:w]
    d[np.arange(1, k)[None, :] >= nhar[:, None]] = 0.0
    return interp_unvoiced(np.concatenate([np.cos(d), np.sin(d)], 1), vuv)


def decode_phase(
    phase: np.ndarray, f0: np.ndarray, rd: np.ndarray, nhar: np.ndarray
) -> np.ndarray:
    """Inverse of encode_phase with the LF phase as fallback, (T, max(nhar))."""
    k = NUM_PHASE_HARMONICS
    width = max(int(nhar.max(initial=0)), 1)
    psi = lf_phase(f0, rd, nhar, width)
    c, s = phase[:, : k - 1], phase[:, k - 1 :]
    w = min(k, width)
    ok = (np.hypot(c, s) >= MIN_PHASE_NORM)[:, : w - 1]
    sub = psi[:, 1:w]
    sub[ok] = np.arctan2(s, c)[:, : w - 1][ok]
    psi[:, 0] = 0.0
    psi[np.arange(width)[None, :] >= nhar[:, None]] = 0.0
    return psi


def encode_eenv(edc: np.ndarray, ampl: np.ndarray, phse: np.ndarray) -> np.ndarray:
    """Modulation depth z = ampl/edc e^{j phse}, (T, 2*C*E) as (real, imag).

    edc and eenv use different analysis windows, so edc can be ~0 at onsets or
    digital silence; such channels get z=0 and |z| is clipped to EENV_MAX_DEPTH
    (phase kept) before interp_unvoiced can spread outliers.
    """
    c, e = EENV_CHANNELS, EENV_HARMONICS
    dc = edc[:, :c, None]
    ratio = np.where(dc > EDC_EPS, ampl[:, :c, :e] / np.maximum(dc, EDC_EPS), 0.0)
    z = np.clip(ratio, -EENV_MAX_DEPTH, EENV_MAX_DEPTH) * np.exp(1j * phse[:, :c, :e])
    z = z.reshape(len(z), -1)
    return np.concatenate([z.real, z.imag], 1)


def encode(
    p: LLSMParams, fs: int, psdres_stats: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Parameters -> (hmc (T, 60), src (T, 215 or 233)). lf0/vuv are left to the caller."""
    vuv = p.f0 > 0
    nspec = p.vt.shape[1] or NFFT // 2 + 1  # vt is (T, 0) when all-unvoiced
    hmc = np.zeros((len(p.f0), HMC_ORDER + 1))
    # a voiced frame in digital silence has vt = -inf: interpolated like the unvoiced ones
    ok = vuv & np.isfinite(p.vt).all(1)
    if ok.any():
        h = p.vt[ok] + source_lip_db(p.f0[ok], p.rd[ok], fs)
        hmc[ok] = db2mc(h, HMC_ORDER, fs)
    hmc = interp_unvoiced(hmc, ok)

    phase = encode_phase(p.psi, p.nhar, vuv)
    psd = db2mc(_resize(p.psd, nspec), PSD_ORDER, fs)
    res = np.zeros_like(p.psd) if p.psdres is None else p.psdres
    psdres = db2mc(_resize(res, nspec), PSDRES_ORDER, fs)
    eenv = interp_unvoiced(encode_eenv(p.edc, p.eenv_ampl, p.eenv_phse), vuv)
    parts = [p.rd[:, None], phase, psd, psdres, eenv]
    if psdres_stats:
        parts.append(psdres_fluct_stats(decode_psdres(psdres, fs), fs))
    return hmc, np.concatenate(parts, 1)


def continuous_lf0(f0: np.ndarray) -> np.ndarray:
    """(T,) F0 -> (T, 1) continuous log-F0 (linear interpolation, edge hold)."""
    vuv = f0 > 0
    lf0 = np.zeros((len(f0), 1))
    lf0[vuv, 0] = np.log(f0[vuv])
    return interp_unvoiced(lf0, vuv)


def encode_features(p: LLSMParams, fs: int, psdres_stats: bool = False) -> np.ndarray:
    """Parameters -> (T, 277 or 295) features (plain continuous lf0, no score fill)."""
    hmc, src = encode(p, fs, psdres_stats)
    vuv = (p.f0 > 0).astype(np.float64)[:, None]
    return np.hstack([hmc, continuous_lf0(p.f0), vuv, src])


def decode(
    hmc: np.ndarray,
    lf0: np.ndarray,
    vuv: np.ndarray,
    src: np.ndarray,
    fs: int,
    vuv_threshold: float = 0.5,
    psdres_sampling: bool = True,
    seed: int | None = 0,
) -> LLSMParams:
    """Streams -> layer-1 parameters.

    The decoded PSDRES includes ``PSDRES_BIAS_DB`` (libllsm2 subtracts LOG2IN(0.375)
    at synthesis, which only suits the unsmoothed residual), so re-encoding decoded
    parameters shifts PSDRES c0 by that bias.

    If ``src`` carries PSDRES statistics and ``psdres_sampling`` is true, a
    fluctuation sampled from them (rng ``seed``) is added to PSDRES. Disable it
    for ground-truth features, whose PSDRES already fluctuates.
    """
    voiced = vuv.reshape(-1) > vuv_threshold
    f0 = np.where(voiced, np.exp(lf0.reshape(-1)), 0.0)
    T = len(f0)
    s = {k: src[:, v] for k, v in SRC_SLICES.items()}
    rd = np.clip(s["rd"][:, 0], *RD_RANGE)
    vt = mc2db(hmc, fs)
    if voiced.any():
        vt[voiced] -= source_lip_db(f0[voiced], rd[voiced], fs)
    nhar = np.zeros(T, dtype=int)
    nhar[voiced] = np.minimum(MAXNHAR, np.floor(fs / 2 / f0[voiced])).astype(int)
    psi = decode_phase(s["phase"], f0, rd, nhar)

    npsd = 256
    psd = _resize(mc2db(s["psd"], fs), npsd)
    psdres = decode_psdres(s["psdres"], fs, npsd)
    if psdres_sampling and src.shape[1] >= SRC_DIM + PSDRES_STAT_DIM:
        stats = src[:, SRC_DIM : SRC_DIM + PSDRES_STAT_DIM]
        psdres += sample_psdres_fluct(stats, fs, npsd, np.random.default_rng(seed))
    c, e = EENV_CHANNELS, EENV_HARMONICS
    n = c * e
    z = (s["eenv"][:, :n] + 1j * s["eenv"][:, n:]).reshape(T, c, e)
    z[~voiced] = 0.0
    ampl = np.minimum(np.abs(z), EENV_MAX_DEPTH)
    return LLSMParams(
        f0=f0,
        rd=rd,
        vt=vt,
        psi=psi,
        nhar=nhar,
        psd=psd,
        psdres=psdres,
        edc=np.ones((T, c)),
        eenv_ampl=ampl,
        eenv_phse=np.angle(z),
    )


def split_features(
    feats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(T, 277) -> (hmc, lf0, vuv, src)."""
    i = np.cumsum(STREAM_SIZES)
    return (
        feats[:, : i[0]],
        feats[:, i[0] : i[1]],
        feats[:, i[1] : i[2]],
        feats[:, i[2] :],
    )


# ---------------------------------------------------------------- synthesis
def synthesize_parts(
    p: LLSMParams, fs: int, frame_period: float = 5, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parameters -> (y, y_sin, y_noise), each trimmed to nfrm * hop samples."""
    pyllsm2 = import_pyllsm2()
    chunk = pyllsm2.Layer1Features.from_arrays(
        p.f0.astype(np.float32),
        p.rd.astype(np.float32),
        p.vt.astype(np.float32),
        p.psi.astype(np.float32),
        fs=fs,
        options=analysis_options(frame_period),
        vsphse_lengths=p.nhar.astype(np.int32),
    )
    try:
        chunk.psd = p.psd
        chunk.psdres = p.psdres
        chunk.edc = p.edc
        ea, ep = np.zeros(chunk.eenv_ampl.shape), np.zeros(chunk.eenv_phse.shape)
        c, e = (
            min(ea.shape[1], p.eenv_ampl.shape[1]),
            min(ea.shape[2], p.eenv_ampl.shape[2]),
        )
        ea[:, :c, :e] = p.eenv_ampl[:, :c, :e]
        ep[:, :c, :e] = p.eenv_phse[:, :c, :e]
        chunk.eenv_ampl, chunk.eenv_phse = ea, ep
        chunk.phasepropagate(1)
        if seed is not None:
            srand(seed)
        out = pyllsm2.synthesize(pyllsm2.SynthesisOptions(fs, use_l1=1), chunk)
        try:
            n = len(p.f0) * _hop(fs, frame_period)
            y, y_sin, y_noise = (
                _fit(np.asarray(v, np.float64), n)
                for v in (out.y, out.y_sin, out.y_noise)
            )
            return y, y_sin, y_noise
        finally:
            out.close()
    finally:
        chunk.close()


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def synthesize(
    p: LLSMParams, fs: int, frame_period: float = 5, seed: int | None = None
) -> np.ndarray:
    return synthesize_parts(p, fs, frame_period, seed)[0]


def synthesize_streams(
    hmc: np.ndarray,
    lf0: np.ndarray,
    vuv: np.ndarray,
    src: np.ndarray,
    fs: int,
    frame_period: float = 5,
    vuv_threshold: float = 0.5,
    seed: int | None = 0,
    psdres_sampling: bool = True,
) -> np.ndarray:
    """Streams -> waveform (``seed`` for libc rand and PSDRES sampling)."""
    p = decode(hmc, lf0, vuv, src, fs, vuv_threshold, psdres_sampling, seed)
    return synthesize(p, fs, frame_period, seed=seed)


# ---------------------------------------------------------------- phase metrics
def harmonic_amplitudes(p: LLSMParams, fs: int) -> np.ndarray:
    """Linear harmonic amplitudes implied by layer 1, (T, W) like ``p.psi``."""
    out = np.zeros(p.psi.shape)
    voiced = np.where(p.f0 > 0)[0]
    if len(voiced) == 0:
        return out
    h = p.vt[voiced] + source_lip_db(p.f0[voiced], p.rd[voiced], fs)
    fax = _faxis(fs)
    k = np.arange(1, p.psi.shape[1] + 1)
    for row, i in zip(h, voiced, strict=True):
        n = min(p.nhar[i], p.psi.shape[1])
        out[i, :n] = 10 ** (np.interp(p.f0[i] * k[:n], fax, row) / 20)
    return out


def harmonic_snr(ref: np.ndarray, y: np.ndarray) -> float:
    n = min(len(ref), len(y))
    r, d = ref[:n], ref[:n] - y[:n]
    return float(10 * np.log10((r**2).sum() / ((d**2).sum() + 1e-20) + 1e-20))


def band_envelope_correlation(ref: np.ndarray, y: np.ndarray, fs: int) -> np.ndarray:
    """Correlation of Hilbert envelopes of band-passed signals, per band in BANDS."""
    from scipy.signal import butter, hilbert, sosfiltfilt

    n = min(len(ref), len(y))
    out = []
    for lo, hi in BANDS:
        if lo == 0:
            sos = butter(6, hi, "low", fs=fs, output="sos")
        else:
            sos = butter(6, [lo, min(hi, 0.99 * fs / 2)], "band", fs=fs, output="sos")
        er = np.abs(hilbert(sosfiltfilt(sos, ref[:n])))
        ey = np.abs(hilbert(sosfiltfilt(sos, y[:n])))
        er, ey = er - er.mean(), ey - ey.mean()
        out.append((er * ey).sum() / np.sqrt((er**2).sum() * (ey**2).sum() + 1e-20))
    return np.array(out)


def phase_distance_by_band(
    psi_hat: np.ndarray,
    psi: np.ndarray,
    f0: np.ndarray,
    nhar: np.ndarray,
    ampl: np.ndarray,
) -> np.ndarray:
    """Amplitude-weighted mean 1 - cos(psi_hat - psi) per band in BANDS."""
    edges = np.array([b[0] for b in BANDS] + [BANDS[-1][1]])
    acc, wsum = np.zeros(len(BANDS)), np.zeros(len(BANDS))
    for i in np.where(f0 > 0)[0]:
        n = min(nhar[i], psi.shape[1], psi_hat.shape[1])
        fk = f0[i] * np.arange(1, n + 1)
        b = np.digitize(fk, edges) - 1
        ok = (b >= 0) & (b < len(BANDS))
        e = 1 - np.cos(psi_hat[i, :n] - psi[i, :n])
        np.add.at(acc, b[ok], (ampl[i, :n] * e)[ok])
        np.add.at(wsum, b[ok], ampl[i, :n][ok])
    return acc / np.maximum(wsum, 1e-20)


def group_delay_distance(
    psi_hat: np.ndarray,
    psi: np.ndarray,
    nhar: np.ndarray,
    k_max: int = NUM_PHASE_HARMONICS,
) -> float:
    """Mean circular distance 1 - cos of psi_{k+1} - psi_k over harmonics < k_max."""
    k = min(k_max, psi.shape[1], psi_hat.shape[1])
    d = np.diff(psi_hat[:, :k], axis=1) - np.diff(psi[:, :k], axis=1)
    m = np.arange(1, k)[None, :] < np.minimum(nhar, k)[:, None]
    return float(np.mean(1 - np.cos(d[m]))) if m.any() else 0.0


def frame_circular_variance(
    psi: np.ndarray, nhar: np.ndarray, k_max: int = NUM_PHASE_HARMONICS
) -> float:
    """Mean 1 - cos(psi_k(t+1) - psi_k(t)) over consecutive voiced frames, k = 2..k_max."""
    k = min(k_max, psi.shape[1])
    n = np.minimum(nhar[:-1], nhar[1:])
    d = psi[1:, 1:k] - psi[:-1, 1:k]
    m = np.arange(1, k)[None, :] < n[:, None]
    return float(np.mean(1 - np.cos(d[m]))) if m.any() else 0.0


def _band_name(lo: int, hi: int) -> str:
    return f"{lo // 1000}_{hi // 1000}k"


def phase_metrics(
    ref: LLSMParams,
    psi_hat: np.ndarray,
    fs: int,
    frame_period: float = 5,
    y_sin_ref: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Phase-only metrics of ``psi_hat`` against ``ref.psi`` (magnitudes from ref)."""
    width = ref.psi.shape[1]
    psi_hat = _fit_width(psi_hat, width)
    if y_sin_ref is None:
        y_sin_ref = synthesize_parts(ref, fs, frame_period, seed)[1]
    hat = dataclasses.replace(ref, psi=psi_hat)
    y_sin = synthesize_parts(hat, fs, frame_period, seed)[1]
    ampl = harmonic_amplitudes(ref, fs)
    out = {"harmonic_snr_db": harmonic_snr(y_sin_ref, y_sin)}
    dist = phase_distance_by_band(psi_hat, ref.psi, ref.f0, ref.nhar, ampl)
    corr = band_envelope_correlation(y_sin_ref, y_sin, fs)
    for (lo, hi), dv, cv in zip(BANDS, dist, corr, strict=True):
        out[f"phase_dist_{_band_name(lo, hi)}"] = float(dv)
        out[f"env_corr_{_band_name(lo, hi)}"] = float(cv)
    out["group_delay_dist"] = group_delay_distance(psi_hat, ref.psi, ref.nhar)
    f2f_ref = frame_circular_variance(ref.psi, ref.nhar)
    out["f2f_circvar"] = frame_circular_variance(psi_hat, ref.nhar)
    out["f2f_circvar_ratio"] = out["f2f_circvar"] / max(f2f_ref, 1e-12)
    return out


def _fit_width(psi: np.ndarray, width: int) -> np.ndarray:
    if psi.shape[1] >= width:
        return psi[:, :width]
    return np.pad(psi, ((0, 0), (0, width - psi.shape[1])))


def phase_report(
    ref: LLSMParams,
    phase_feat: np.ndarray,
    fs: int,
    frame_period: float = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Metrics of predicted phase features and of the LF-phase baseline.

    Args:
        ref: reference parameters (e.g. decoded ground-truth features).
        phase_feat: predicted (T, 126) phase part of the ``src`` stream.
        fs: sampling rate.
        frame_period: frame period in ms.
        seed: libc rand seed for synthesis.

    Returns:
        dict with keys ``pred/<metric>`` and ``lf/<metric>``.
    """
    y_sin_ref = synthesize_parts(ref, fs, frame_period, seed)[1]
    width = ref.psi.shape[1]
    psi_pred = decode_phase(phase_feat, ref.f0, ref.rd, ref.nhar)
    psi_lf = lf_phase(ref.f0, ref.rd, ref.nhar, width)
    out = {}
    for name, psi in (("pred", psi_pred), ("lf", psi_lf)):
        m = phase_metrics(ref, psi, fs, frame_period, y_sin_ref=y_sin_ref, seed=seed)
        out.update({f"{name}/{k}": v for k, v in m.items()})
    return out


# ---------------------------------------------------------------- PSDRES metrics
def decode_psdres(psdres_mc: np.ndarray, fs: int, npsd: int = 256) -> np.ndarray:
    """(T, 16) mel-cepstrum part of ``src`` -> (T, npsd) residual in dB."""
    return _resize(mc2db(psdres_mc, fs), npsd) + PSDRES_BIAS_DB


def _psdres_bands(res: np.ndarray, fs: int) -> np.ndarray:
    """(T, npsd) -> (T, B) band means over BANDS + (16 kHz, Nyquist)."""
    f = np.linspace(0, fs / 2, res.shape[1])
    edges = [*BANDS, (BANDS[-1][1], fs / 2 + 1)]
    return np.stack([res[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in edges], 1)


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """(T, B) -> (max_lag, B) normalised autocorrelation; 0 for constant bands."""
    x = x - x.mean(0)
    var = (x**2).sum(0)
    out = np.stack([(x[lag:] * x[:-lag]).sum(0) for lag in range(1, max_lag + 1)])
    return np.where(var > 1e-12, out / np.maximum(var, 1e-12), 0.0)


def _log_ms(x: np.ndarray) -> np.ndarray:
    """(T, B) -> (T // 2 + 1, B) log modulation spectrum (dB) of each trajectory."""
    return 10 * np.log10(np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2 + 1e-6)


def _corrcoef(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(0)
    sd = np.sqrt((x**2).sum(0))
    c = (x.T @ x) / np.maximum(np.outer(sd, sd), 1e-12)
    return np.where(np.outer(sd, sd) > 1e-12, c, 0.0)


def psdres_metrics(
    ref: np.ndarray, pred: np.ndarray, fs: int, max_lag: int = 10
) -> dict[str, float]:
    """Fluctuation statistics of a PSDRES trajectory (T, npsd) against the reference.

    Point errors are not used: a regression model collapses PSDRES to its mean, so
    these compare variance, distribution, temporal and cross-frequency structure.
    """
    from scipy.stats import wasserstein_distance

    br, bp = _psdres_bands(ref, fs), _psdres_bands(pred, fs)
    var_ratio = bp.var(0) / np.maximum(br.var(0), 1e-12)
    wd = [wasserstein_distance(br[:, b], bp[:, b]) for b in range(br.shape[1])]
    n = len(ref)
    return {
        "var_ratio": float(var_ratio.mean()),
        "log_var_ratio_abs": float(np.abs(np.log(np.maximum(var_ratio, 1e-6))).mean()),
        "wasserstein_db": float(np.mean(wd)),
        "acf_dist": float(
            np.sqrt(((_acf(br, max_lag) - _acf(bp, max_lag)) ** 2).mean())
        ),
        "ms_dist_db": float(np.sqrt(((_log_ms(br) - _log_ms(bp)) ** 2).mean())),
        "corr_frobenius": float(
            np.linalg.norm(_corrcoef(ref) - _corrcoef(pred)) / ref.shape[1]
        ),
        "num_frames": float(n),
    }


def psdres_report(
    ref_mc: np.ndarray,
    pred_mc: np.ndarray,
    fs: int,
    pred_stats: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """PSDRES metrics of the prediction and of the all-mean (zero-variance) baseline.

    Args:
        ref_mc: reference (T, 16) psdres part of ``src``.
        pred_mc: predicted (T, 16) psdres part of ``src``.
        fs: sampling rate.
        pred_stats: predicted (T, 18) PSDRES statistics, if any.
        seed: rng seed of the sampled fluctuation.

    Returns:
        dict with keys ``pred/<metric>`` and ``mean/<metric>``, and
        ``stoch/<metric>`` (prediction + sampled fluctuation) with ``pred_stats``.
    """
    ref = decode_psdres(ref_mc, fs)
    pred = decode_psdres(pred_mc, fs)
    cases: list[tuple[str, np.ndarray]] = [("pred", pred)]
    if pred_stats is not None:
        rng = np.random.default_rng(seed)
        fluct = sample_psdres_fluct(pred_stats, fs, ref.shape[1], rng)
        cases.append(("stoch", pred + fluct))
    cases.append(("mean", np.broadcast_to(ref.mean(0), ref.shape)))
    out = {}
    for name, x in cases:
        m = psdres_metrics(ref, x, fs)
        m.pop("num_frames")
        out.update({f"{name}/{k}": v for k, v in m.items()})
    return out


# ---------------------------------------------------------------- PSDRES sampling
def _moving_mean(x: np.ndarray, win: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(x, win, axis=0, mode="nearest")


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    """x delayed by k frames along axis 0 (first frame repeated)."""
    return np.concatenate([np.repeat(x[:1], k, 0), x[:-k]])


def psdres_fluct_stats(res: np.ndarray, fs: int) -> np.ndarray:
    """(T, npsd) PSDRES in dB -> (T, 18) [log std, k1, k2] of the band fluctuations.

    The fluctuation is the band-mean trajectory minus its ``PSDRES_MEAN_WIN`` moving
    mean; its local (auto)covariances over ``PSDRES_STAT_WIN`` frames give the std
    and the AR(2) reflection coefficients (Levinson-Durbin).
    """
    b = _psdres_bands(res, fs)
    r = b - _moving_mean(b, PSDRES_MEAN_WIN)
    c0, c1, c2 = (
        _moving_mean(r * _lag(r, k) if k else r**2, PSDRES_STAT_WIN) for k in range(3)
    )
    c0 = np.maximum(c0, 1e-6)
    k1 = np.clip(c1 / c0, -PSDRES_MAX_REFL, PSDRES_MAX_REFL)
    k2 = np.clip((c2 - k1 * c1) / (c0 * (1 - k1**2)), -PSDRES_MAX_REFL, PSDRES_MAX_REFL)
    return np.concatenate([0.5 * np.log(c0), k1, k2], 1)


@functools.cache
def _band_basis(npsd: int, fs: int) -> np.ndarray:
    """(B, npsd) linear interpolation of band values at the band centres."""
    edges = [*BANDS, (BANDS[-1][1], fs / 2)]
    centres = [(lo + hi) / 2 for lo, hi in edges]
    f = np.linspace(0, fs / 2, npsd)
    return np.stack([np.interp(f, centres, e) for e in np.eye(len(edges))])


def sample_psdres_fluct(
    stats: np.ndarray, fs: int, npsd: int, rng: np.random.Generator
) -> np.ndarray:
    """(T, 18) statistics -> (T, npsd) sampled PSDRES fluctuation in dB.

    Each band follows a time-varying AR(2) process with the given reflection
    coefficients, whose stationary std is the given std.
    """
    nb = PSDRES_STAT_BANDS
    std = np.exp(stats[:, :nb])
    k1, k2 = (
        np.clip(stats[:, i * nb : (i + 1) * nb], -PSDRES_MAX_REFL, PSDRES_MAX_REFL)
        for i in (1, 2)
    )
    a1, a2 = k1 * (1 - k2), k2
    gain = std * np.sqrt((1 - k1**2) * (1 - k2**2))
    i = np.arange(nb)
    corr = PSDRES_BAND_CORR ** np.abs(i[:, None] - i[None, :])
    e = rng.standard_normal((len(stats), nb)) @ np.linalg.cholesky(corr).T
    x = np.zeros_like(e)
    x1, x2 = std[0] * rng.standard_normal(nb), np.zeros(nb)  # rough initial state
    for t in range(len(e)):
        x[t] = a1[t] * x1 + a2[t] * x2 + gain[t] * e[t]
        x1, x2 = x[t], x1
    return x @ _band_basis(npsd, fs)


# ---------------------------------------------------------------- F0 / V/UV cleanup
VOWELS = frozenset("aiueoN")
UPPER_VOWELS = frozenset("AIUEO")  # devoiced vowels: always unvoiced
VOICED_CONSONANTS = frozenset({"m", "n", "r", "g", "b", "d", "z", "j", "w", "y"})
UNVOICED_CONSONANTS = frozenset({"s", "sh", "k", "t", "ts", "ch", "h", "f", "p"})
FRICATIVES = frozenset({"s", "sh", "ts", "ch"})
VUV_EDGE = 3  # frames dropped at both ends of a phone for the "core" statistics
HNR_BAND_HZ = 4000


def suppress_f0_outliers(
    f0: np.ndarray, win: int = 7, cent: float = 100.0
) -> tuple[np.ndarray, int]:
    """Replace F0 outliers by the median of the voiced run (other frames unchanged).

    Within each voiced run (``f0 > 0``) of at least ``win`` frames, a frame whose F0
    deviates from the centred ``win``-frame median by more than ``cent`` is replaced
    by that median. The window is clipped at the run edges. Returns ``(f0, count)``.
    """
    f0 = np.asarray(f0, np.float64)
    out = f0.copy()
    voiced = np.r_[False, f0 > 0, False]
    edges = np.flatnonzero(voiced[1:] != voiced[:-1]).reshape(-1, 2)
    half = win // 2
    count = 0
    for s, e in edges:
        if e - s < win:
            continue
        run = f0[s:e]
        for i in range(e - s):
            med = np.median(run[max(0, i - half) : i + half + 1])
            if abs(1200 * np.log2(run[i] / med)) > cent:
                out[s + i] = med
                count += 1
    return out, count


def phone_name(context: str) -> str:
    """Current phoneme of a full-context label (palatalised ``ky`` -> ``k``)."""
    p = context.split("-")[1].split("+")[0]
    return p[:-1] if len(p) == 2 and p.endswith("y") and p != "sh" else p


def phones_per_frame(labels: Any, num_frames: int, frame_period: float) -> np.ndarray:  # noqa: ANN401  # hts label
    """Phoneme of every frame ("xx" where no label covers it)."""
    unit = int(frame_period * 1e4)  # HTS time unit is 100 ns
    ph = np.full(num_frames, "xx", dtype=object)
    for st, en, ctx in zip(
        labels.start_times, labels.end_times, labels.contexts, strict=True
    ):
        ph[int(st) // unit : min(num_frames, int(en) // unit)] = phone_name(ctx)
    return ph


def phone_group(phones: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean frame masks of each phoneme group."""
    return {
        "vowel": np.isin(phones, list(VOWELS)),
        "voiced_consonant": np.isin(phones, list(VOICED_CONSONANTS)),
        "unvoiced_consonant": np.isin(phones, list(UNVOICED_CONSONANTS)),
        "upper_vowel": np.isin(phones, list(UPPER_VOWELS)),
        "pau": phones == "pau",
    }


def core_mask(phones: np.ndarray, edge: int = VUV_EDGE) -> np.ndarray:
    """Frames of runs of the same phoneme, without ``edge`` frames at both ends."""
    core = np.zeros(len(phones), bool)
    if len(phones) == 0:
        return core
    b = np.flatnonzero(np.r_[True, phones[1:] != phones[:-1], True])
    for s, e in itertools.pairwise(b):
        if e - s > 2 * edge:
            core[s + edge : e - edge] = True
    return core


def hnr_w4k(
    x: np.ndarray, f0: np.ndarray, fs: int, frame_period: float = 5
) -> np.ndarray:
    """Per-frame harmonic-to-noise ratio (dB) below 4 kHz from libllsm2's split.

    ``10 log10(E[x - x_ap] / E[x_ap])`` of 1024-point Hann STFT power (NFFT-point
    FFT) over 0-``HNR_BAND_HZ``, where ``x_ap`` is the aperiodic part that
    ``pyllsm2.analyze_chunk`` returns for the given F0 (one value per frame).
    """
    pyllsm2 = import_pyllsm2()
    hop, n = _hop(fs, frame_period), len(f0)
    x = np.asarray(x, np.float64)
    xs = np.pad(x[: n * hop + hop], (0, max(0, n * hop + hop - len(x))))
    l0, xap = pyllsm2.analyze_chunk(
        analysis_options(frame_period),
        xs.astype(np.float32),
        fs,
        np.array(f0, dtype=np.float32, copy=True),
        return_xap=True,
    )
    l0.close()
    xap = np.asarray(xap, np.float64)[: len(xs)]
    band = np.fft.rfftfreq(NFFT, 1 / fs) <= HNR_BAND_HZ
    w = np.hanning(1024)
    idx = np.arange(n)[:, None] * hop + (NFFT // 2 - 512) + np.arange(1024)[None]

    def power(sig: np.ndarray) -> np.ndarray:
        pad = np.pad(sig, (NFFT // 2, NFFT // 2 + n * hop))
        return (np.abs(np.fft.rfft(pad[idx] * w, NFFT)) ** 2)[:, band].sum(1) + 1e-20

    return 10 * np.log10(power(xs - xap) / power(xap))


def apply_vuv(
    f0: np.ndarray,
    hnr: np.ndarray,
    threshold: float,
    phones: np.ndarray,
    voiced_phone_threshold: float | None = None,
) -> np.ndarray:
    """F0 with unvoiced frames zeroed: HNR below ``threshold`` or devoiced vowels.

    ``voiced_phone_threshold`` replaces ``threshold`` (if lower) in the frames of
    vowels and voiced consonants.
    """
    g = phone_group(phones)
    th = np.full(len(f0), threshold, np.float64)
    if voiced_phone_threshold is not None:
        th[g["vowel"] | g["voiced_consonant"]] = min(threshold, voiced_phone_threshold)
    voiced = (f0 > 0) & (hnr >= th) & ~g["upper_vowel"]
    return np.where(voiced, f0, 0.0)


def _vowel_holes(
    voiced: np.ndarray, phones: np.ndarray, max_frames: int
) -> list[tuple[int, int]]:
    """Unvoiced runs of <= ``max_frames`` between voiced frames, inside voiced
    phonemes (vowels and voiced consonants) and touching a vowel."""
    g = phone_group(phones)
    vowel, allowed = g["vowel"], g["vowel"] | g["voiced_consonant"]
    edges = np.flatnonzero(np.diff(np.r_[0, ~voiced, 0])).reshape(-1, 2)
    return [
        (int(s), int(e))
        for s, e in edges
        if s > 0
        and e < len(voiced)
        and e - s <= max_frames
        and allowed[s:e].all()
        and vowel[s:e].any()
    ]


def _log_interp(f0: np.ndarray, s: int, e: int) -> np.ndarray:
    """F0 of frames ``s:e`` log-linearly interpolated from ``f0[s - 1]`` and ``f0[e]``."""
    a, b = np.log(f0[s - 1]), np.log(f0[e])
    return np.exp(a + (b - a) * np.arange(1, e - s + 1) / (e - s + 1))


def fill_vowel_f0_gaps(
    f0: np.ndarray, phones: np.ndarray, max_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the F0 extractor's dropouts (F0 = 0) inside vowels.

    harvest sometimes drops a loud, steady vowel (e.g. a high /i/) for 100 ms or
    more; the HNR of those frames, measured with F0 = 0, is then meaningless. Gaps
    found by ``_vowel_holes`` are log-linearly interpolated; the caller re-measures
    the HNR there with the filled F0. Returns ``(f0, gap mask)``.
    """
    f0 = np.asarray(f0, np.float64).copy()
    mask = np.zeros(len(f0), bool)
    for s, e in _vowel_holes(f0 > 0, phones, max_frames):
        f0[s:e] = _log_interp(f0, s, e)
        mask[s:e] = True
    return f0, mask


def limit_f0_deviation(f0: np.ndarray, sure: np.ndarray, cent: float) -> np.ndarray:
    """Replace unreliable F0 far from its reliable surroundings.

    Voiced frames outside ``sure`` that deviate by more than ``cent`` from the
    log-linear interpolation of the ``sure`` frames take the interpolated value.
    """
    sure = sure & (f0 > 0)
    if not sure.any():
        return f0
    base = np.exp(continuous_lf0(np.where(sure, f0, 0.0))[:, 0])
    ratio = np.where(f0 > 0, f0, base) / base
    return np.where(~sure & (np.abs(1200 * np.log2(ratio)) > cent), base, f0)


def fill_f0_dropouts(
    f0: np.ndarray, other: np.ndarray, phones: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use ``other`` (F0 of a second extractor) where ``f0`` is 0 in voiced phonemes.

    harvest sometimes loses a loud, steady vowel for 300 ms or more, where
    interpolation gives a wrong F0. The caller re-measures the HNR of the filled
    frames. Returns ``(f0, filled mask)``.
    """
    g = phone_group(phones)
    mask = (f0 <= 0) & (other > 0) & (g["vowel"] | g["voiced_consonant"])
    return np.where(mask, other, f0), mask


def fill_vowel_vuv_holes(
    f0: np.ndarray, f0_cand: np.ndarray, phones: np.ndarray, max_frames: int
) -> tuple[np.ndarray, int]:
    """Voice short unvoiced holes inside vowels (HNR dips at fast transitions).

    Holes found by ``_vowel_holes`` take ``f0_cand`` (F0 before the V/UV decision)
    or, where it is 0, the log-linear interpolation. Returns ``(f0, frames)``.
    """
    f0 = np.asarray(f0, np.float64).copy()
    count = 0
    for s, e in _vowel_holes(f0 > 0, phones, max_frames):
        f0[s:e] = np.where(f0_cand[s:e] > 0, f0_cand[s:e], _log_interp(f0, s, e))
        count += e - s
    return f0, count


def fit_vuv_threshold(
    hnr: np.ndarray,
    voiced: np.ndarray,
    phones: np.ndarray,
    core: np.ndarray,
    percentile: float = 99.5,
) -> tuple[float, dict[str, float]]:
    """HNR threshold keeping ``percentile`` % of voiced vowel-core frames voiced.

    Inputs are concatenated over utterances (``voiced``: harvest V/UV, ``core``:
    ``core_mask``). Also returns the voiced rate (%) of each phoneme group at the
    threshold; ``upper_vowel`` is measured before it is forced unvoiced. Without
    any voiced vowel-core frame the threshold is NaN (no V/UV decision by HNR).
    """
    g = phone_group(phones)
    ok = voiced & np.isfinite(hnr)
    vowel_core = hnr[g["vowel"] & core & ok]
    if len(vowel_core) == 0:
        return float("nan"), {k: float("nan") for k in g}
    th = float(np.percentile(vowel_core, 100 - percentile))
    v = ok & (hnr >= th)
    rates = {
        k: float(100 * v[m].mean()) if m.any() else float("nan") for k, m in g.items()
    }
    return th, rates


def fricative_tail_mask(
    phones: np.ndarray, lo: float = 0.5, hi: float = 0.9, min_len: int = 8
) -> np.ndarray:
    """Frames at ``lo``-``hi`` of each fricative / affricate (s sh ts ch) run.

    Runs shorter than ``min_len`` frames are skipped. The head is excluded since
    the preceding voiced vowel may leak into it.
    """
    mask = np.zeros(len(phones), bool)
    if len(phones) == 0:
        return mask
    fric = np.isin(phones, list(FRICATIVES))
    b = np.flatnonzero(np.r_[True, phones[1:] != phones[:-1], True])
    for s, e in itertools.pairwise(b):
        if fric[s] and e - s >= min_len:
            mask[int(s + lo * (e - s)) : int(np.ceil(s + hi * (e - s)))] = True
    return mask


def eer_threshold(
    pos: np.ndarray, neg: np.ndarray, max_candidates: int = 20000
) -> float:
    """Threshold minimising the balanced error (voiced = ``hnr >= th``).

    Error = (rate of ``pos < th`` + rate of ``neg >= th``) / 2. Candidates are all
    unique values, or a 0.05 dB grid if there are more than ``max_candidates``.
    """
    cand = np.unique(np.concatenate([pos, neg]))
    if len(cand) > max_candidates:
        cand = np.arange(cand[0], cand[-1] + 0.05, 0.05)
    fnr = np.searchsorted(np.sort(pos), cand, "left") / len(pos)
    fpr = 1 - np.searchsorted(np.sort(neg), cand, "left") / len(neg)
    return float(cand[np.argmin(fnr + fpr)])


def fit_vuv_threshold_eer(
    hnr: np.ndarray,
    voiced: np.ndarray,
    phones: np.ndarray,
    core: np.ndarray,
    fric: np.ndarray,
    min_unvoiced: int = 200,
) -> float:
    """Balanced-error threshold between voiced vowel cores and fricative tails.

    ``fric`` (``fricative_tail_mask``) frames are used whether or not harvest finds
    them voiced. NaN if either group has too few frames.
    """
    ok = np.isfinite(hnr)
    pos = hnr[phone_group(phones)["vowel"] & core & voiced & ok]
    neg = hnr[fric & ok]
    if len(pos) == 0 or len(neg) < min_unvoiced:
        return float("nan")
    return eer_threshold(pos, neg)


def group_voiced_rates(
    hnr: np.ndarray, voiced: np.ndarray, phones: np.ndarray, threshold: float
) -> dict[str, float]:
    """Voiced rate (%) of each phoneme group for the HNR threshold."""
    v = voiced & np.isfinite(hnr) & (hnr >= threshold)
    return {
        k: float(100 * v[m].mean()) if m.any() else float("nan")
        for k, m in phone_group(phones).items()
    }


def fit_f0_margin(
    semitones: np.ndarray, lo_pct: float = 1, hi_pct: float = 99, extra: float = 1
) -> tuple[int, int]:
    """(below, above) search margins in semitones from F0 minus note pitch.

    Falls back to the default (6, 2) without any voiced frame on a note.
    """
    if len(semitones) == 0:
        return 6, 2
    lo = np.percentile(semitones, lo_pct)
    hi = np.percentile(semitones, hi_pct)
    return int(np.ceil(-lo + extra)), int(np.ceil(hi + extra))


# old names of vuv_threshold_method (accepted for compatibility)
VUV_METHOD_ALIASES = {"fric_eer": "vowel_fric_err"}


def fit_vuv_params(
    stats: list[dict[str, np.ndarray]],
    percentile: float,
    method: str = "vowel_pct",
    margin_percentile: tuple[float, float] = (1, 99),
) -> dict[str, object]:
    """V/UV threshold and F0 search margin (``llsm_fit_json``) from per-utterance stats.

    ``stats``: dicts of ``hnr``, ``voiced``, ``phones``, ``core``, ``fric`` (per frame)
    and ``semitones`` (voiced F0 - note). ``method``: ``vowel_pct`` or
    ``vowel_fric_err`` (old name ``fric_eer``). Used by ``nnsvs-fit-llsm-vuv`` and
    ``nnsvs.label_refine``.
    """
    cat = {k: np.concatenate([s[k] for s in stats]) for k in stats[0]}
    th, rates = fit_vuv_threshold(
        cat["hnr"], cat["voiced"], cat["phones"], cat["core"], percentile
    )
    margin = fit_f0_margin(cat["semitones"], *margin_percentile)
    log = logging.getLogger("nnsvs")
    th_eer = fit_vuv_threshold_eer(
        cat["hnr"], cat["voiced"], cat["phones"], cat["core"], cat["fric"]
    )
    method = VUV_METHOD_ALIASES.get(method, method)
    thresholds = {"vowel_pct": th, "vowel_fric_err": th_eer}
    if method not in thresholds:
        raise ValueError(f"unknown vuv_threshold_method: {method}")
    rates_by_method = {"vowel_pct": rates}
    if not np.isnan(th_eer):
        rates_by_method["vowel_fric_err"] = group_voiced_rates(
            cat["hnr"], cat["voiced"], cat["phones"], th_eer
        )
    if method == "vowel_fric_err" and np.isnan(th_eer):
        log.warning("too few fricative frames: fall back to vowel_pct")
        method = "vowel_pct"
    th, rates = thresholds[method], rates_by_method[method]
    if np.isnan(th):
        logging.getLogger("nnsvs").warning(
            "no voiced vowel frames: V/UV is decided by harvest only"
        )
    return {
        "vuv_hnr_threshold": None if np.isnan(th) else th,
        "vuv_threshold_method": method,
        "thresholds": {k: None if np.isnan(v) else v for k, v in thresholds.items()},
        "voiced_rate_percent_by_method": rates_by_method,
        "vuv_auto_percentile": percentile,
        "voiced_rate_percent": rates,  # upper_vowel is before it is forced unvoiced
        "f0_range_margin": list(margin),
        # F0 - note (semitones); heavy tails are mostly octave errors of the wide range
        "f0_semitone_percentiles": {
            str(q): float(np.percentile(cat["semitones"], q))
            for q in (0.1, 1, 5, 50, 95, 99, 99.9)
            if len(cat["semitones"])
        },
        "num_utterances": len(stats),
    }
