"""LLSM features with a soft V/UV (0..1) instead of a binary decision.

The vuv stream holds the voicing ``v``: how much the analysis with F0 is trusted over
the one without F0. F0 is continuous (always > 0), so a wrong decision cannot turn a
voiced frame into noise. ``v >= 0.5`` gives the binary V/UV of the usual features.

1. F0: harvest and FCPE candidates, chosen per frame by the periodicity of the waveform
   and the continuity of the path (``fuse_f0``), then cleaned (``clean_f0``).
2. v: the periodicity at that F0, or the dominance of the low band if larger
   (``voicing``).
3. Features: the noise parts of the voiced and unvoiced analyses mixed by v
   (``encode_soft``).

These are inputs for the acoustic model and wavehax. FCPE needs ``torchfcpe``.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

from nnsvs import llsm
from nnsvs.pitch import extract_smoothed_continuous_f0

F0_RANGE = (60.0, 1200.0)
FRAMES_PER_SEC = 200
FS_F0 = 16000  # sampling rate of FCPE and the periodicity
HOP_F0 = FS_F0 // FRAMES_PER_SEC

# fuse_f0: weights of the costs
VOTE = 0.3  # reward for other candidates within 50 cent
OCTAVE = 0.02  # penalty per octave below 200 Hz, against subharmonics
JUMP = 1.0  # penalty per octave between frames (up to one octave)

# Bands (Hz) of the noise envelope in pyllsm2, the last one cut at 20 kHz
EENV_BANDS = ((60, 2000), (2000, 4000), (4000, 8000), (8000, 20000))
EENV_F0 = 100  # fundamental (Hz) of the noise envelope in unvoiced frames

_TF32_LOCK = threading.Lock()


# -------------------------------------------------------------------------- F0
def normalize_band(y: np.ndarray) -> np.ndarray:
    """Limit a 16 kHz waveform to 40-2000 Hz and normalize its level."""
    y = sosfiltfilt(butter(4, [40, 2000], "band", fs=FS_F0, output="sos"), y)
    return y / (np.sqrt(np.mean(y**2)) + 1e-12)


def periodicity(y: np.ndarray, f0: np.ndarray, tol: float = 0.03) -> np.ndarray:
    """Correlation (0..1) of ``y`` (see normalize_band) with itself one period later.

    The window is 10, 20 or 40 ms (about two periods). The best lag within ``tol`` of the
    period is taken. 0 where ``f0`` is 0.
    """
    pad = 1200
    y = np.pad(y, pad)
    center = np.arange(len(f0)) * HOP_F0 + pad
    period = np.where(f0 > 0, FS_F0 / np.maximum(f0, 50), 0)
    best = np.zeros(len(f0))
    for win, lo, hi in ((160, 0, 80), (320, 80, 160), (640, 160, np.inf)):
        i = np.flatnonzero((period > lo) & (period <= hi))
        if not len(i):
            continue
        for scale in np.linspace(1 - tol, 1 + tol, 7):
            lag = period[i] * scale
            k = lag.astype(int)
            frac = (lag - k)[:, None]
            start = center[i] - (lag / 2).astype(int) - win // 2
            at = start[:, None] + np.arange(win)
            a = y[at]
            b = (1 - frac) * y[at + k[:, None]] + frac * y[at + k[:, None] + 1]
            norm = np.sqrt((a**2).sum(1) * (b**2).sum(1) + 1e-9)
            best[i] = np.maximum(best[i], (a * b).sum(1) / norm)
    return np.clip(best, 0, 1)


def fuse_f0(y: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choose one of the F0 candidates (K >= 2, T) per frame (Viterbi).

    ``y`` is the 16 kHz waveform. Returns F0 (0 if no candidate has F0) and its
    periodicity.
    """
    num, length = cand.shape
    ok = cand > 0
    y = normalize_band(np.pad(y, (0, max(0, (length + 1) * HOP_F0 - len(y)))))
    r = np.stack([periodicity(y, c) for c in cand])
    octave = np.log2(np.where(ok, cand, 1))
    votes = np.stack(
        [(ok & (np.abs(octave - o) * 1200 < 50)).sum(0) - 1 for o in octave]
    )
    cost = (1 - r) - VOTE * votes / (num - 1) - OCTAVE * (octave - np.log2(200))
    cost = np.where(ok, cost, 9.0)

    back = np.zeros((num, length), int)
    for t in range(1, length):
        jump = np.minimum(np.abs(octave[:, t, None] - octave[:, t - 1]), 1)
        both = ok[:, t, None] & ok[:, t - 1]
        total = np.where(both, JUMP * jump, 0) + cost[:, t - 1]
        back[:, t] = total.argmin(1)
        cost[:, t] += total.min(1)
    path = np.zeros(length, int)
    path[-1] = cost[:, -1].argmin()
    for t in range(length - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    at = path, np.arange(length)
    return cand[at], r[at]


def harvest_f0(x: np.ndarray, fs: int) -> np.ndarray:
    """F0 by harvest and stonemask, 0: not found."""
    import pyworld

    f0, t = pyworld.harvest(  # ty: ignore[missing-attribute]
        x, fs, f0_floor=F0_RANGE[0], f0_ceil=F0_RANGE[1], frame_period=5
    )
    return pyworld.stonemask(x, f0, t, fs)  # ty: ignore[missing-attribute]


def load_fcpe(device: str = "cpu") -> Any:  # noqa: ANN401  # optional module
    """FCPE with its bundled weights."""
    from torchfcpe import spawn_bundled_infer_model  # ty: ignore[import-not-found]

    return spawn_bundled_infer_model(device)


@contextmanager
def _no_conv_tf32() -> Generator[None]:
    """Full float32 convolutions on CUDA, one thread at a time.

    With TF32 (default of PyTorch), F0 can jump to another peak in unclear frames and
    differ from CPU. The flag is shared by all threads of the process: without the lock,
    a thread would restore it while another one is running.
    """
    from torch.backends import cudnn

    with _TF32_LOCK:
        old = cudnn.allow_tf32
        cudnn.allow_tf32 = False
        try:
            yield
        finally:
            cudnn.allow_tf32 = old


def fcpe_f0(model: Any, y: np.ndarray) -> np.ndarray:  # noqa: ANN401  # torchfcpe model
    """F0 of a 16 kHz waveform by FCPE without its V/UV threshold (10 ms -> 5 ms)."""
    import torch

    device = next(model.parameters()).device
    wav = torch.from_numpy(y.astype(np.float32)).to(device)[None, :, None]
    with torch.no_grad(), _no_conv_tf32():
        f0 = model.infer(
            wav, sr=FS_F0, threshold=0.0, f0_min=F0_RANGE[0], f0_max=F0_RANGE[1]
        )
    f0 = f0[0, :, 0].cpu().numpy()
    half = np.arange(len(y) // HOP_F0)
    a = f0[np.minimum(half // 2, len(f0) - 1)]
    b = f0[np.minimum((half + 1) // 2, len(f0) - 1)]
    return np.sqrt(a * b)  # 0 if either is 0


def clean_f0(x: np.ndarray, f0: np.ndarray, r: np.ndarray, fs: int) -> np.ndarray:
    """Continuous F0 (always > 0) from the fused F0 and its periodicity.

    Clearly periodic frames are refined by llsm. The others are replaced if they are
    more than 300 cent off the interpolation of the reliable frames.
    """
    f0 = np.where(r >= 0.9, llsm.refine_f0(x, f0, fs), f0)
    f0 = llsm.limit_f0_deviation(f0, smooth(r) >= 0.8, 300)
    f0, _ = llsm.suppress_f0_outliers(f0, 7, 100)
    lf0 = llsm.continuous_lf0(f0)
    return np.exp(extract_smoothed_continuous_f0(lf0, FRAMES_PER_SEC, cutoff=20)[:, 0])


# --------------------------------------------------------------------- voicing
def smooth(v: np.ndarray) -> np.ndarray:
    """Moving average over 5 frames (Hann)."""
    w = np.hanning(7)[1:-1]
    return np.convolve(np.pad(v, 2, "edge"), w / w.sum(), "valid")


def smoothstep(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """S-curve from 0 at ``lo`` to 1 at ``hi``."""
    u = np.clip((v - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)


def frames(x: np.ndarray, num_frames: int, hop: int, size: int) -> np.ndarray:
    """(T, size) windows centered at the frames."""
    x = np.pad(x[: num_frames * hop], (size // 2, size))
    return x[np.arange(num_frames)[:, None] * hop + np.arange(size)]


def low_band_ratio(x: np.ndarray, num_frames: int, fs: int) -> np.ndarray:
    """Power below 1 kHz over the power above (dB), 15 ms window."""
    size, nfft = int(fs * 0.015), 1024
    w = np.hanning(size + 2)[1:-1]
    seg = frames(x, num_frames, fs // FRAMES_PER_SEC, size)
    power = np.abs(np.fft.rfft(seg * w, nfft)) ** 2
    k = 1000 * nfft // fs
    low, high = power[:, 1:k].sum(1), power[:, k:].sum(1)
    return 10 * np.log10((low + 1e-9) / (high + 1e-9))


def voicing(x: np.ndarray, r: np.ndarray, fs: int) -> np.ndarray:
    """v (0..1). The low band keeps irregular voices (onset, fry, voiced stop) voiced."""
    low = smoothstep(low_band_ratio(x, len(r), fs), 0, 6)
    return np.maximum(smoothstep(smooth(r), 0.3, 0.7), low)


# -------------------------------------------------------------------- features
def unvoiced_eenv(x: np.ndarray, num_frames: int, fs: int) -> np.ndarray:
    """Noise envelope of unvoiced frames, (T, 32) like ``llsm.encode_eenv``.

    A Fourier series of 100 Hz is fitted to the squared waveform of each band within
    10 ms, because the analysis without F0 has no envelope.
    """
    size = fs // EENV_F0
    t = np.arange(size) - size // 2
    w = np.hanning(size + 1)[:-1]
    basis = [np.ones(size)]
    for k in range(1, llsm.EENV_HARMONICS + 1):
        phase = 2 * np.pi * k * t / size
        basis += [np.cos(phase), np.sin(phase)]
    b = np.stack(basis, 1)
    inv = np.linalg.inv(b.T @ (w[:, None] * b))
    z = []
    for band in EENV_BANDS:
        y = sosfiltfilt(
            butter(2, band, "band", fs=fs, output="sos"),
            x[: num_frames * fs // FRAMES_PER_SEC],
        )
        seg = frames(y**2, num_frames, fs // FRAMES_PER_SEC, size)
        c = (seg * w) @ b @ inv  # weighted least squares
        dc = np.maximum(c[:, :1], seg.mean(1, keepdims=True) * 0.3 + 1e-14)
        z.append((c[:, 1::2] - 1j * c[:, 2::2]) / dc)
    z = np.concatenate(z, 1)
    z = z * np.minimum(1, llsm.EENV_MAX_DEPTH / np.maximum(np.abs(z), 1e-9))
    return np.concatenate([z.real, z.imag], 1)


def encode_soft(
    x: np.ndarray, f0: np.ndarray, v: np.ndarray, fs: int
) -> tuple[np.ndarray, np.ndarray]:
    """(hmc, src with the PSDRES statistics) for a continuous F0 and v."""
    voiced = llsm.analyze(x, f0, fs, refine=False)
    noise = llsm.analyze(x, np.zeros_like(f0), fs, refine=False)
    assert voiced.psdres is not None
    assert noise.psdres is not None
    w = v[:, None]
    power = w * 10 ** (voiced.psd / 10) + (1 - w) * 10 ** (noise.psd / 10)
    mixed = replace(
        voiced,
        psd=10 * np.log10(power + 1e-30),
        psdres=w * voiced.psdres + (1 - w) * noise.psdres,
        eenv_ampl=voiced.eenv_ampl * w[:, :, None],
    )
    hmc, src = llsm.encode(mixed, fs, psdres_stats=True)
    off, eenv = v < 0.5, llsm.SRC_SLICES["eenv"]
    src[off, eenv] = unvoiced_eenv(x, len(f0), fs)[off]
    return hmc, src


def extract(x: np.ndarray, y: np.ndarray, fcpe: np.ndarray, fs: int) -> np.ndarray:
    """(T, 295) features [hmc, lf0, v, src] at 5 ms.

    ``y`` is ``x`` at 16 kHz and ``fcpe`` its F0 by ``fcpe_f0``.
    """
    hop = fs // FRAMES_PER_SEC
    n = len(x) // hop
    x = np.ascontiguousarray(x[: n * hop], np.float64)
    cand = [np.nan_to_num(f) for f in (harvest_f0(x, fs), fcpe)]
    f0, r = fuse_f0(y, np.stack([np.pad(f, (0, max(0, n - len(f))))[:n] for f in cand]))
    f0 = clean_f0(x, f0, r, fs)
    v = voicing(x, r, fs)
    hmc, src = encode_soft(x, f0, v, fs)
    return np.hstack([hmc, np.log(f0)[:, None], v[:, None], src]).astype(np.float32)
