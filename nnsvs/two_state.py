"""Silent and sounding states of a singing voice, and the edges between them.

One model that generates both states smears the sudden changes between them: sound leaks
into the closure of a plosive and into the silence before a phrase. With two models that
are switched at the edges, no smearing is possible in the feature domain.

- :func:`find_edges` and :func:`silent_frames` measure the states of a recording.
- :func:`edge_features` turns them into input features of the two models.
- :func:`fill_gaps` makes the targets of each model continuous across the other state.
- :func:`edge_targets` and :func:`decode_edges` are for a model that predicts the edges
  from the score.

An edge ``(i, s)`` is the first frame ``i`` after the change, and its direction ``s``:
``+1`` where a sound starts, ``-1`` where it stops.
"""

from collections.abc import Collection, Sequence
from itertools import pairwise

import numpy as np

REST = frozenset({"pau", "sil", "br"})
STOP = frozenset(
    [
        "t",
        "k",
        "ts",
        "ch",
        "ty",
        "ky",
        "p",
        "py",
        "d",
        "g",
        "b",
        "dy",
        "gy",
        "by",
        "j",
        "z",
    ]  # incl. affricates
)
GLOTTAL = frozenset({"GlottalStop"})
VOWEL = frozenset(["a", "i", "u", "e", "o", "N", "A", "I", "U", "E", "O"])
CLOSURE = frozenset({"cl"})

RATE = 2000  # of the envelope [Hz]
MARGIN = 260  # edges closer to the ends of the recording are not reliable [1 / RATE]
SIDE = 30  # the level of each side of an edge is averaged over this [1 / RATE]


def _envelope(x: np.ndarray, fs: int, low: float, high: float) -> np.ndarray:
    """Amplitude envelope of a band, smoothed by a Hann window of 3 ms, at ``RATE``"""
    n = len(x)
    m = int(2 ** np.ceil(np.log2(n + fs // 10)))
    f = np.fft.fftfreq(m, 1 / fs)
    band = np.clip((f - low * 0.9) / (low * 0.2), 0, 1)
    band *= np.clip((high * 1.1 - f) / (high * 0.2), 0, 1)
    power = np.abs(np.fft.ifft(np.fft.fft(x, m) * band * 2)) ** 2
    win = np.hanning(int(3 * fs / 1000) + 2)[1:-1]
    power = np.fft.irfft(np.fft.rfft(power) * np.fft.rfft(win / win.sum(), m), m)
    power = np.roll(power, -(len(win) // 2))
    index = np.round(np.arange(int(np.ceil(n * RATE / fs))) * fs / RATE).astype(int)
    return np.sqrt(np.maximum(power[index[index < n]], 0))


def _largest_rise(env: np.ndarray, start: int, end: int) -> tuple[int, float]:
    """(time, size [dB]) of the largest rise of the level in ``[start, end)``"""
    power = np.cumsum(np.r_[0, env**2])
    k = np.arange(max(start, SIDE), min(end, len(env) - SIDE - 1))
    if len(k) == 0:
        return 0, 0.0
    after, before = power[k + SIDE] - power[k], power[k] - power[k - SIDE]
    rise = 10 * np.log10((after + 1e-9) / (before + 1e-9))
    i = int(np.argmax(rise))
    return int(k[i]), float(rise[i])


def _frame_size(frame_period: float) -> int:
    size = round(frame_period * RATE / 1000)
    if size < 1 or abs(size - frame_period * RATE / 1000) > 1e-6:
        raise ValueError(f"frame_period must be a multiple of 0.5 ms: {frame_period}")
    return size


def find_edges(
    x: np.ndarray,
    fs: int,
    phones: Sequence[tuple[str, float, float]],
    frame_period: float = 5,
    rest: Collection[str] = REST,
    stop: Collection[str] = STOP,
    glottal: Collection[str] = GLOTTAL,
    vowel: Collection[str] = VOWEL,
    closure: Collection[str] = CLOSURE,
) -> np.ndarray:
    """Find the sudden starts and stops of the voice near the phone boundaries.

    The edges are the end of a rest, the burst of a plosive, both ends of a glottal stop
    and the start of a closure after a vowel. Gradual changes are not edges.

    The ringing of the band filter moves an edge into a very quiet silence (by 3 to 8 ms
    at -60 dB, 1 ms or less on average in real recordings).

    Args:
        x (np.ndarray): waveform in [-1, 1].
        fs (int): sampling rate.
        phones (list): (phone, start, end) in seconds.
        frame_period (float): frame period in milliseconds.

    Returns:
        np.ndarray: edges (N, 2), sorted by time.
    """
    size = _frame_size(frame_period)
    env, high = _envelope(x, fs, 120, 20000), _envelope(x, fs, 2000, 16000)
    n = len(env)
    out = {}

    def add(t: int, rise: float, min_rise: float, stops: bool = False) -> None:
        if rise > min_rise and MARGIN < t < n - MARGIN:
            out[int(np.ceil((n - t if stops else t) / size))] = -1 if stops else 1

    for (prev, _, _), (phone, start, end) in pairwise(phones):
        a, b = int(round(start * RATE, 6)), int(round(end * RATE, 6))
        if prev in rest and phone not in rest:
            add(*_largest_rise(env, a - 60, min(a + 100, b + 20)), 15)
        if phone in stop:
            add(*_largest_rise(high, a - 10, b + 10), 10)
        if prev in glottal and phone in vowel:
            add(*_largest_rise(env, a - 60, a + 60), 10)
        if prev in vowel and (phone in stop or phone in glottal or phone in closure):
            add(*_largest_rise(env[::-1], n - a - 60, n - a + 60), 10, stops=True)
    return np.array(sorted(out.items()), int).reshape(-1, 2)


def silent_frames(
    x: np.ndarray,
    fs: int,
    edges: np.ndarray,
    frame_period: float = 5,
    max_rise: float = 6.0,
    max_level: float = -25.0,
) -> np.ndarray:
    """Silent frames: from each edge outwards, until the level rises.

    Args:
        edges (np.ndarray): output of :func:`find_edges`.
        max_rise (float): allowed rise from the floor next to the edge [dB].
        max_level (float): allowed level relative to the loud (90 percentile) frames
            [dB]. Without it, the voiced closure of g, d and b lets whole vowels in.

    Returns:
        np.ndarray: bool (T,).
    """
    size = _frame_size(frame_period)
    env = _envelope(x, fs, 120, 20000)
    n = len(env) // size
    out = np.zeros(n, bool)
    if n == 0:
        return out
    level = 10 * np.log10((env[: n * size].reshape(n, size) ** 2).mean(1) + 1e-12)
    top = np.percentile(level, 90) + max_level
    for i, direction in edges:
        outside = np.arange(i - 1, -1, -1) if direction > 0 else np.arange(i, n)
        if len(outside) < 4 or i >= n:
            continue
        floor = 10 * np.log10(np.mean(10 ** (level[outside[1:4]] / 10)))
        loud = np.flatnonzero(level[outside[1:]] > min(floor + max_rise, top))
        size_ = loud[0] + 1 if len(loud) else len(outside)
        if size_ > 1:  # otherwise it is not quiet next to the edge
            out[outside[:size_]] = True
    return out


def edge_features(silent: np.ndarray, edges: np.ndarray, width: int = 16) -> np.ndarray:
    """Input features (T, 3) of the two models.

    The time from the nearest edge (-1 to 1 within ``width`` frames), the direction of
    the edge, and whether the frame is silent.
    """
    n = len(silent)
    out = np.zeros((n, 3), np.float32)
    out[:, 2] = silent
    edges = edges[(edges[:, 0] > 0) & (edges[:, 0] < n)]
    if len(edges):
        dist = np.arange(n)[:, None] + 0.5 - edges[:, 0]
        nearest = np.abs(dist).argmin(1)
        dist = np.take_along_axis(dist, nearest[:, None], 1)[:, 0] / width
        near = np.abs(dist) <= 1
        out[near, 0], out[near, 1] = dist[near], edges[nearest[near], 1]
    return out


def fill_gaps(y: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Replace the frames not in ``keep`` by linear interpolation of the others"""
    if keep.all() or not keep.any():
        return y
    known, gap = np.flatnonzero(keep), np.flatnonzero(~keep)
    j = np.searchsorted(known, gap)
    a, b = known[np.maximum(j - 1, 0)], known[np.minimum(j, len(known) - 1)]
    w = np.where(b > a, (gap - a) / np.maximum(b - a, 1), 0)[:, None]
    out = y.copy()
    out[gap] = (1 - w) * y[a] + w * y[b]
    return out


def edge_targets(silent: np.ndarray, edges: np.ndarray, near: int = 2) -> np.ndarray:
    """Binary targets (T, 3) of the edge predictor: silent, start and stop.

    The start and the stop are widened to ``2 * near`` frames.
    """
    out = np.zeros((len(silent), 3), np.float32)
    out[:, 0] = silent
    for i, direction in edges:
        out[max(0, i - near) : i + near, 1 if direction > 0 else 2] = 1
    return out


def decode_edges(
    prob: np.ndarray,
    silent_threshold: float = 0.5,
    edge_threshold: float = 0.4,
    near: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Silent frames (T,) and edges (N, 2) from the output (T, 3) of the edge predictor.

    The edges are the ends of the silent parts where the start or the stop is probable.
    Edges without silence (voiced plosives) can be read from the peaks of the start and
    the stop, but they did not change the synthesized sound.
    """
    silent = prob[:, 0] > silent_threshold
    edges = []
    for i in np.flatnonzero(silent[1:] != silent[:-1]) + 1:
        direction = 1 if silent[i - 1] else -1
        p = prob[max(0, i - near) : i + near, 1 if direction > 0 else 2]
        if p.max() > edge_threshold:
            edges.append((i, direction))
    return silent, np.array(edges, int).reshape(-1, 2)
