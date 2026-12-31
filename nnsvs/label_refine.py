"""Phoneme boundary refinement by the llsm HNR V/UV switch (before training).

Moves three kinds of boundaries to the nearest V/UV switch of ``llsm.hnr_w4k``:

- vowel -> unvoiced consonant (VC): end of the voiced run
- unvoiced consonant -> vowel (CV): start of the voiced run
- pau -> vowel (PV): start of the voiced run with an energy rise (breath stays in pau)
- vowel -> pau (VP, optional): end of the voiced run (provisional). Off by default:
  the original label was best in the user's listening test.

Other boundaries (voiced consonants, devoiced vowels ``A I U E O``, ``cl``, ...) are
kept. The F0 search range and the HNR threshold are fitted once per DB on the
original labels by ``llsm.fit_vuv_params`` (same as ``nnsvs-fit-llsm-vuv``; see
``FitConfig``); the threshold is ``vowel_fric_err`` (balanced error of vowel cores vs
fricative tails). Holes of up to
``fill_holes`` unvoiced frames are closed before searching for switches (a switch
must last 2 frames).

All boundaries of an utterance are decided at once by DP, referring only to the
original label (no sequential update). Candidates are all positions within
``search_ms`` of the original boundary that keep the constraints; the score is
minus the distance to the nearest switch. Constraints: boundary order, every
phoneme >= 1 frame and >= ``min_ratio`` x its original length, and a consonant
(or pau) must not grow to ``growth_limit`` x its original length or more.
"""

import dataclasses
import importlib
import itertools
import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Self

import numpy as np

VOWELS = frozenset("aiueo")
UNVOICED = frozenset(
    ["s", "sh", "h", "f", "hy", "k", "t", "p", "ky", "ty", "py", "ch", "ts"]
)
PAUSES = frozenset({"pau", "sil"})
# (left kind, right kind) -> boundary type
BOUNDARY_TYPES = {
    ("V", "U"): "VC",
    ("U", "V"): "CV",
    ("P", "V"): "PV",
    ("V", "P"): "VP",
}
GROWTH_KINDS = frozenset("UP")  # kinds whose growth is limited by growth_limit
RATE_GROUPS = {
    "vowel": VOWELS,
    "h/f": frozenset({"h", "f", "hy"}),
    "s/sh": frozenset({"s", "sh"}),
    "plosive": frozenset({"k", "t", "p", "ky", "ty", "py"}),
    "affricate": frozenset({"ch", "ts"}),
    "upper_vowel": frozenset("AIUEO"),
}
HNR_CHUNK_FRAMES = 6000  # 30 s at 5 ms: bounds the memory of llsm.hnr_w4k
ENERGY_WIN = 1024  # same window as llsm.hnr_w4k
# harvest_chunk: 30 s chunks with 1 s of context on each side. Whole-song harvest is
# superlinear in time (RTF 0.05 for 24 s, 0.24 for 311 s) and needs 3.7 GB for 5 min
HARVEST_CHUNK_FRAMES = 6000
HARVEST_PAD_FRAMES = 200
GB_PER_SONG = 3.0  # memory estimate of one song (about 2.4 GB for 4 minutes)
GB_PER_SONG_CHUNKED = 1.5  # harvest_chunk: all


@dataclasses.dataclass(frozen=True)
class RefineConfig:
    search_ms: float = 200
    min_ratio: float = 0.3
    growth_limit: float = 2.0  # <= 1: no limit
    fill_holes: int = 3  # frames
    pau_vowel_energy_db: float = 6.0
    # V->pau: kept off (the original label was best in the user's listening test)
    refine_v_pau: bool = False
    frame_period: float = 5

    @property
    def search(self) -> int:
        return round(self.search_ms / self.frame_period)

    @property
    def unit(self) -> int:  # 100 ns per frame
        return round(self.frame_period * 1e4)


@dataclasses.dataclass
class Label:
    """HTS-style label (``start end text``, mono or full-context)."""

    starts: list[int]
    ends: list[int]
    texts: list[str]

    @classmethod
    def load(cls, path: str | Path) -> Self:
        rows = [ln.split(maxsplit=2) for ln in Path(path).read_text().splitlines()]
        rows = [r for r in rows if len(r) == 3]
        return cls(
            [int(r[0]) for r in rows], [int(r[1]) for r in rows], [r[2] for r in rows]
        )

    def save(self, path: str | Path) -> None:
        rows = zip(self.starts, self.ends, self.texts, strict=True)
        Path(path).write_text("".join(f"{s} {e} {t}\n" for s, e, t in rows))

    @property
    def phones(self) -> list[str]:
        return [phone_of(t) for t in self.texts]


def phone_of(text: str) -> str:
    """Phoneme of a mono or full-context label text."""
    if "-" in text and "+" in text:
        return text.split("-")[1].split("+")[0]
    return text


def kind_of(phone: str) -> str:
    if phone in VOWELS:
        return "V"
    if phone in UNVOICED:
        return "U"
    return "P" if phone in PAUSES else "o"


def need_of(length: int, min_ratio: float) -> int:
    """Shortest allowed length (frames) of a phoneme of original ``length``."""
    return 0 if length <= 0 else min(length, max(1, math.ceil(min_ratio * length)))


def close_holes(v: np.ndarray, n: int) -> np.ndarray:
    """Close inner unvoiced runs of at most ``n`` frames."""
    v = v.copy()
    if n <= 0 or len(v) == 0:
        return v
    edges = np.flatnonzero(np.diff(np.r_[1, v.astype(np.int8), 1]))
    for s, e in edges.reshape(-1, 2):
        if s > 0 and e < len(v) and e - s <= n:
            v[s:e] = True
    return v


def v_pau_switches(
    v: np.ndarray,  # for other methods (under study)
    energy: np.ndarray,  # for other methods (under study)
    off: np.ndarray,
) -> np.ndarray:
    """Candidate frames of vowel -> pau boundaries (``refine_v_pau``).

    Provisional: end of the voiced run (same as VC). Policy: the voiced decay
    stays in the vowel, only unvoiced reverb / breath goes to pau. Replace this
    function to change the method.
    """
    return off


def switch_masks(
    v: np.ndarray, energy: np.ndarray, rise_db: float
) -> dict[str, np.ndarray]:
    """Candidate frames of each boundary type (``VC``, ``CV``, ``PV``, ``VP``).

    VC: a 2-frame voiced run ends; CV: one starts; PV: CV with the mean energy of
    the next 3 frames >= ``rise_db`` above the previous 3 frames; VP:
    ``v_pau_switches``.
    """
    n = len(v)
    off, on, on_rise = (np.zeros(n, bool) for _ in range(3))
    if n >= 4:
        p = slice(2, n - 1)
        off[p] = v[:-3] & v[1:-2] & ~v[2:-1] & ~v[3:]
        on[p] = ~v[:-3] & ~v[1:-2] & v[2:-1] & v[3:]
    if n >= 6:
        c = np.cumsum(np.r_[0.0, energy])
        p = np.arange(3, n - 2)
        rise = (c[p + 3] - c[p]) / 3 - (c[p] - c[p - 3]) / 3
        on_rise[p] = on[p] & (rise >= rise_db)
    vp = v_pau_switches(v, energy, off)
    return {"VC": off, "CV": on, "PV": on_rise, "VP": vp}


def boundary_types(phones: Sequence[str], cfg: RefineConfig) -> list[str | None]:
    """Target type of each boundary (``len(phones) + 1``; ends are None)."""
    kinds = [kind_of(p) for p in phones]
    out: list[str | None] = [None]
    for a, b in itertools.pairwise(kinds):
        t = BOUNDARY_TYPES.get((a, b))
        out.append(None if t == "VP" and not cfg.refine_v_pau else t)
    return [*out, None]


def candidates(
    p0: np.ndarray,
    phones: Sequence[str],
    types: Sequence[str | None],
    masks: dict[str, np.ndarray],
    cfg: RefineConfig,
    guard: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(positions, scores) of each boundary.

    Non-target boundaries and boundaries without a switch in range keep their
    original position only.
    """
    n = len(masks["VC"])
    kinds = [kind_of(p) for p in phones]
    g = cfg.growth_limit if guard and cfg.growth_limit > 1 else None
    out = []
    for k, t in enumerate(types):
        keep = (np.array([p0[k]]), np.zeros(1))
        if t is None or not 3 <= p0[k] <= n - 3:
            out.append(keep)
            continue
        ll, lr = p0[k] - p0[k - 1], p0[k + 1] - p0[k]
        lo = p0[k - 1] + need_of(ll, cfg.min_ratio) if ll > 0 else p0[k]
        hi = p0[k + 1] - need_of(lr, cfg.min_ratio) if lr > 0 else p0[k]
        pau = t in ("PV", "VP")
        if g is not None:  # the growing side must stay < g x its original length
            if kinds[k] in GROWTH_KINDS or pau:
                lo = max(lo, p0[k] - math.ceil((g - 1) * lr) + 1)
            if kinds[k - 1] in GROWTH_KINDS or pau:
                hi = min(hi, p0[k] + math.ceil((g - 1) * ll) - 1)
        lo, hi = max(lo, p0[k] - cfg.search, 3), min(hi, p0[k] + cfg.search, n - 3)
        mask = masks[t]
        cross = lo + np.flatnonzero(mask[lo : hi + 1]) if lo <= hi else np.array([])
        if len(cross) == 0:
            out.append(keep)
            continue
        pos = np.arange(lo, hi + 1)
        dist = np.abs(pos[:, None] - cross[None, :]).min(1)
        score = -dist - 0.01 * np.abs(pos - p0[k])
        if not lo <= p0[k] <= hi:
            pos, score = np.r_[pos, p0[k]], np.r_[score, -2.0 * cfg.search]
        out.append((pos, score))
    return out


def solve(
    cands: Sequence[tuple[np.ndarray, np.ndarray]],
    p0: np.ndarray,
    phones: Sequence[str],
    cfg: RefineConfig,
    guard: bool = True,
) -> np.ndarray:
    """Boundary positions maximising the total score under the constraints (DP)."""
    kinds = [kind_of(p) for p in phones]
    g = cfg.growth_limit if guard and cfg.growth_limit > 1 else None
    best = cands[0][1].astype(float)
    back = []
    for k in range(1, len(cands)):
        length = int(p0[k] - p0[k - 1])
        d = cands[k][0][:, None] - cands[k - 1][0][None, :]
        feas = d >= need_of(length, cfg.min_ratio)
        if g is not None and kinds[k - 1] in GROWTH_KINDS and length > 0:
            feas &= d < g * length
        m = np.where(feas, best[None, :], -np.inf)
        i = m.argmax(1)
        best = m[np.arange(len(i)), i] + cands[k][1]
        back.append(i)
    j = int(np.argmax(best))
    out = np.zeros(len(cands), int)
    for k in range(len(cands) - 1, -1, -1):
        out[k] = cands[k][0][j]
        if k:
            j = back[k - 1][j]
    return out


def frame_boundaries(label: Label, cfg: RefineConfig) -> np.ndarray:
    return np.round(np.r_[label.starts, label.ends[-1:]] / cfg.unit).astype(int)


def refine_utterance(
    label: Label,
    hnr: np.ndarray,
    energy: np.ndarray,
    threshold: float,
    cfg: RefineConfig,
) -> dict:
    """Original / refined / unguarded boundary frames and the boundary types."""
    phones = label.phones
    p0 = frame_boundaries(label, cfg)
    types = boundary_types(phones, cfg)
    for k in range(1, len(phones)):  # gaps / overlaps: keep
        if label.ends[k - 1] != label.starts[k]:
            types[k] = None
    v = close_holes(hnr >= threshold, cfg.fill_holes)
    masks = switch_masks(v, energy, cfg.pau_vowel_energy_db)
    p1 = solve(candidates(p0, phones, types, masks, cfg), p0, phones, cfg)
    pu = solve(candidates(p0, phones, types, masks, cfg, False), p0, phones, cfg, False)
    return {"p0": p0, "p1": p1, "unguarded": pu, "types": types}


def apply_boundaries(
    label: Label, p0: np.ndarray, p1: np.ndarray, cfg: RefineConfig
) -> Label:
    """Label with moved boundaries (unmoved times are kept as they are)."""
    starts, ends = list(label.starts), list(label.ends)
    for k in np.flatnonzero(p0 != p1):
        t = int(p1[k]) * cfg.unit
        if k < len(starts):
            starts[k] = t
        if k > 0:
            ends[k - 1] = t
    return Label(starts, ends, list(label.texts))


def sync_label(orig: Label, refined: Label, target: Label) -> Label:
    """``target`` (e.g. a subset of ``orig``) with the boundary moves of ``refined``.

    Lines are matched by (time, text) to the lines of ``orig``; others are kept.
    """
    starts = {
        (s, t): r
        for s, t, r in zip(orig.starts, orig.texts, refined.starts, strict=True)
    }
    ends = {
        (e, t): r for e, t, r in zip(orig.ends, orig.texts, refined.ends, strict=True)
    }
    return Label(
        [
            starts.get((s, t), s)
            for s, t in zip(target.starts, target.texts, strict=True)
        ],
        [ends.get((e, t), e) for e, t in zip(target.ends, target.texts, strict=True)],
        list(target.texts),
    )


# --- features -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class FitConfig:
    """F0 range and HNR threshold fitting (``llsm.fit_vuv_params``).

    1st pass: F0 scan (``f0_scan_method``) within the song's note range +-
    ``scan_margin`` semitones -> F0 margin. 2nd pass: ``f0_extractor`` within the
    fitted margin -> HNR, V/UV threshold and the refinement.
    """

    sample_rate: int = 48000
    f0_scan_method: str = "harvest"  # harvest | dio (dio + stonemask)
    f0_extractor: str = "harvest"
    scan_margin: tuple[float, float] = (12, 12)  # = data_source.WIDE_F0_MARGIN
    margin_percentile: tuple[float, float] = (1, 99)
    vuv_percentile: float = 99.5
    threshold_method: str = "vowel_fric_err"
    correct_vuv: bool = False  # zero F0 away from notes (as acoustic.correct_vuv)
    f0_range: tuple[float, float] = (70, 1200)  # Hz, songs without notes
    res_type: str = "scipy"
    frame_period: float = 5
    # harvest of 30 s chunks (faster, less memory; F0 differs slightly from the
    # whole-song harvest): none, scan (1st pass only) or all (both passes)
    harvest_chunk: str = "none"

    def chunked(self, scan: bool) -> bool:
        if self.harvest_chunk not in ("none", "scan", "all"):
            raise ValueError(f"unknown harvest_chunk: {self.harvest_chunk}")
        return self.harvest_chunk == "all" or (scan and self.harvest_chunk == "scan")


NOTE_RE = re.compile(r"/E:([^\]/]+)\]")


def note_pitches(texts: Sequence[str]) -> np.ndarray:
    """MIDI note of each full-context label line (0: no note / mono label)."""
    import librosa

    out = np.zeros(len(texts))
    for i, t in enumerate(texts):
        m = NOTE_RE.search(t)
        if m and m.group(1) != "xx":
            out[i] = librosa.note_to_midi(m.group(1))
    return out


def frame_notes(label: Label, pitches: np.ndarray, cfg: RefineConfig) -> np.ndarray:
    """MIDI note of each frame of the aligned ``label`` (0: no note)."""
    p0 = frame_boundaries(label, cfg)
    out = np.zeros(max(int(p0[-1]), 0))
    for k, m in enumerate(pitches):
        out[max(p0[k], 0) : max(p0[k + 1], 0)] = m
    return out


def _fit_len(x: np.ndarray, n: int) -> np.ndarray:
    return np.pad(x[:n], (0, max(0, n - len(x))))


def harvest_chunked(
    x: np.ndarray, fs: int, frame_period: float, lo: float, hi: float
) -> np.ndarray:
    """harvest of ``HARVEST_CHUNK_FRAMES`` chunks with ``HARVEST_PAD_FRAMES`` of context.

    Same frames as the whole-signal harvest; a short last chunk (< 1/3) is merged
    into the previous one.
    """
    import pyworld

    hop = round(fs * frame_period / 1000)
    n = int(1000 * len(x) / fs / frame_period) + 1
    ch, pad = HARVEST_CHUNK_FRAMES, HARVEST_PAD_FRAMES
    starts = list(range(0, n, ch))
    if len(starts) > 1 and n - starts[-1] < ch // 3:
        starts.pop()
    f0 = np.zeros(n)
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else n
        a, b = max(0, s - pad), min(n, e + pad)
        f, _ = pyworld.harvest(  # ty: ignore[missing-attribute]  # untyped C extension
            np.ascontiguousarray(x[a * hop : (b + 1) * hop]),
            fs,
            frame_period=frame_period,
            f0_floor=lo,
            f0_ceil=hi,
        )
        m = min(e, a + len(f)) - s
        f0[s : s + m] = np.maximum(f[s - a : s - a + m], 0)
    return f0


def _f0(
    x: np.ndarray,
    fs: int,
    notes: np.ndarray,
    margin: tuple[float, float],
    method: str,
    fit: FitConfig,
    chunked: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """F0 within the song's note range + ``margin`` (``fit.f0_range`` without notes).

    Returns the extracted F0 and the F0 after ``fit.correct_vuv``.
    """
    from nnsvs.data.data_source import (
        _correct_vuv_by_score,
        _extract_f0,
        _f0_search_range,
    )

    if (notes > 0).any():
        lo, hi = _f0_search_range(notes[:, None], 0, None, None, margin)
    else:
        lo, hi = fit.f0_range
    if chunked and method == "harvest":
        raw = harvest_chunked(x, fs, fit.frame_period, lo, hi)
    else:
        raw, _ = _extract_f0(x, fs, method, fit.frame_period, lo, hi, None, None)
    f0 = raw
    if fit.correct_vuv and (notes > 0).any():
        score = _fit_len(
            np.where(notes > 0, 440 * 2 ** ((notes - 69) / 12), 0), len(f0)
        )
        f0 = _correct_vuv_by_score(f0, score, fit.frame_period)
    return raw, f0


def load_wav(path: str | Path, fit: FitConfig) -> tuple[np.ndarray, int]:
    import librosa
    import soundfile as sf

    x, fs = sf.read(path)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != fit.sample_rate:
        x = librosa.resample(
            x, orig_sr=fs, target_sr=fit.sample_rate, res_type=fit.res_type
        )
    return np.ascontiguousarray(x, np.float64), fit.sample_rate


def scan_semitones(
    wav_path: str | Path,
    notes: np.ndarray,
    fit: FitConfig,
    wav_cache: str | Path | None = None,
) -> np.ndarray:
    """1st pass: voiced F0 - note (semitones) with the wide scan range.

    ``wav_cache``: save the loaded (resampled) waveform for ``analyze``.
    """
    x, fs = load_wav(wav_path, fit)
    if wav_cache is not None:
        np.save(wav_cache, x)
    _, f0 = _f0(
        x, fs, notes, fit.scan_margin, fit.f0_scan_method, fit, fit.chunked(True)
    )
    nt = _fit_len(notes, len(f0))
    both = (f0 > 0) & (nt > 0)
    return 12 * np.log2(f0[both] / (440 * 2 ** ((nt[both] - 69) / 12)))


def frame_energy(x: np.ndarray, n: int, hop: int) -> np.ndarray:
    """Hann-weighted power (dB) centred on each of ``n`` frames (same window as hnr_w4k).

    Computed in chunks of ``HNR_CHUNK_FRAMES`` frames (bounded memory).
    """
    from numpy.lib.stride_tricks import sliding_window_view

    w2 = np.hanning(ENERGY_WIN) ** 2
    xp = np.pad(x**2, (ENERGY_WIN // 2, ENERGY_WIN + n * hop))
    power = np.zeros(n)
    for s in range(0, n, HNR_CHUNK_FRAMES):
        e = min(n, s + HNR_CHUNK_FRAMES)
        seg = xp[s * hop : (e - 1) * hop + ENERGY_WIN]
        frames = sliding_window_view(seg, ENERGY_WIN)[::hop]
        # power[k] = sum_j x^2[k hop - W/2 + j] w2[W - 1 - j] (= the full convolution)
        power[s:e] = frames[: e - s] @ w2[::-1]
    return 10 * np.log10(np.maximum(power, 0) + 1e-20)


def analyze(
    wav_path: str | Path,
    notes: np.ndarray,
    margin: tuple[float, float],
    fit: FitConfig,
    wav_cache: str | Path | None = None,
    feature_cache: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """2nd pass: V/UV, HNR (``llsm.hnr_w4k``) and frame energy (dB).

    ``wav_cache``: waveform saved by ``scan_semitones`` (deleted after loading).
    ``feature_cache``: save the extracted F0 (before ``correct_vuv``) and the HNR
    (npz) for the acoustic features (``LLSMAcousticSource(cache_dir=...)``).
    """
    from nnsvs import llsm

    if wav_cache is not None and Path(wav_cache).exists():
        x, fs = np.load(wav_cache), fit.sample_rate
        Path(wav_cache).unlink()
    else:
        x, fs = load_wav(wav_path, fit)
    raw, f0 = _f0(x, fs, notes, margin, fit.f0_extractor, fit, fit.chunked(False))
    n, hop = len(f0), round(fs * fit.frame_period / 1000)
    ch = HNR_CHUNK_FRAMES
    hnr = np.concatenate(
        [
            llsm.hnr_w4k(
                x[s * hop : (s + ch + 1) * hop], f0[s : s + ch], fs, fit.frame_period
            )
            for s in range(0, n, ch)
        ]
    )
    if feature_cache is not None:
        np.savez(
            feature_cache,
            f0=raw,
            hnr=hnr,
            f0_range_margin=np.asarray(margin, float),
            f0_extractor=fit.f0_extractor,
            sample_rate=fs,
            frame_period=fit.frame_period,
        )
    return {"voiced": f0 > 0, "hnr": hnr, "energy": frame_energy(x, n, hop)}


def frame_phones(label: Label, n: int, cfg: RefineConfig) -> np.ndarray:
    ph = np.full(n, "xx", dtype=object)
    p0 = frame_boundaries(label, cfg)
    for k, p in enumerate(label.phones):
        ph[max(p0[k], 0) : max(min(p0[k + 1], n), 0)] = p
    return ph


def fit_stats(
    label: Label, feat: dict[str, np.ndarray], semitones: np.ndarray, cfg: RefineConfig
) -> dict[str, np.ndarray]:
    """Per-utterance input of ``llsm.fit_vuv_params``."""
    from nnsvs import llsm

    ph = frame_phones(label, len(feat["hnr"]), cfg)
    return {
        "hnr": feat["hnr"],
        "voiced": feat["voiced"],
        "phones": ph.astype(str),
        "core": llsm.core_mask(ph),
        "fric": llsm.fricative_tail_mask(ph),
        "semitones": semitones,
    }


def available_memory_gb() -> float | None:
    """Available memory (psutil, else /proc/meminfo; None if unknown)."""
    try:
        psutil = importlib.import_module("psutil")
        return psutil.virtual_memory().available / 2**30
    except ImportError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


def limit_workers(num_workers: int, gb_per_job: float = GB_PER_SONG) -> int:
    """``num_workers`` limited by the available memory (``gb_per_job`` per song)."""
    n = max(1, num_workers)
    avail = available_memory_gb()
    if avail is None:
        return n
    m = max(1, min(n, int(avail // gb_per_job)))
    if m < n:
        logging.getLogger("nnsvs").warning(
            "num_workers %d -> %d (available memory %.1f GB)", n, m, avail
        )
    return m


# --- report -------------------------------------------------------------------


def _move_stats(ms: np.ndarray) -> dict[str, float]:
    a = np.abs(ms)
    return {
        "n": len(ms),
        "zero_pct": float(100 * (a == 0).mean()),
        "median": float(np.median(ms)),
        "p10": float(np.percentile(ms, 10)),
        "p90": float(np.percentile(ms, 90)),
        "abs_p90": float(np.percentile(a, 90)),
        "abs_p99": float(np.percentile(a, 99)),
        "abs_max": float(a.max()),
        "over_100ms": int((a > 100).sum()),
    }


def _group_rates(
    phones: Sequence[str], p: np.ndarray, v: np.ndarray, acc: dict[str, list[int]]
) -> None:
    for k, ph in enumerate(phones):
        for g, members in RATE_GROUPS.items():
            if ph in members:
                s, e = max(int(p[k]), 0), min(int(p[k + 1]), len(v))
                a = acc.setdefault(g, [0, 0, 0, 0])
                a[0] += v[s:e].sum() if e > s else 0
                a[1] += max(e - s, 0)
                a[2] += int(p[k + 1] - p[k])
                a[3] += 1


def make_report(
    names: Sequence[str],
    labels: Sequence[Label],
    hnrs: Sequence[np.ndarray],
    results: Sequence[dict],
    threshold: float,
    method: str,
    cfg: RefineConfig,
    top_n: int = 20,
) -> dict:
    moves: dict[str, list[float]] = {}
    top: list[dict] = []
    before: dict[str, list[int]] = {}
    after: dict[str, list[int]] = {}
    rejected = 0
    for name, lab, hnr, r in zip(names, labels, hnrs, results, strict=True):
        phones = lab.phones
        v = hnr >= threshold
        _group_rates(phones, r["p0"], v, before)
        _group_rates(phones, r["p1"], v, after)
        for k, t in enumerate(r["types"]):
            if t is None:
                continue
            ms = float(r["p1"][k] - r["p0"][k]) * cfg.frame_period
            moves.setdefault(t, []).append(ms)
            rejected += int(r["unguarded"][k] != r["p1"][k])
            if ms:
                top.append(
                    {
                        "utt": name,
                        "index": k,
                        "type": t,
                        "phones": f"{phones[k - 1]}|{phones[k]}",
                        "time_s": lab.starts[k] / 1e7,
                        "move_ms": ms,
                    }
                )
    top.sort(key=lambda x: -abs(x["move_ms"]))
    allm = (
        np.concatenate([np.asarray(m) for m in moves.values()])
        if moves
        else np.zeros(0)
    )

    def rates(acc: dict[str, list[int]]) -> dict[str, dict[str, float]]:
        return {
            g: {
                "voiced_pct": 100 * a[0] / max(a[1], 1),
                "mean_ms": a[2] / max(a[3], 1) * cfg.frame_period,
            }
            for g, a in acc.items()
        }

    return {
        "threshold_db": threshold,
        "threshold_method": method,
        "config": dataclasses.asdict(cfg),
        "num_utterances": len(names),
        "moves_ms": {t: _move_stats(np.asarray(m)) for t, m in moves.items()},
        "moves_ms_all": _move_stats(allm) if len(allm) else None,
        "guard_rejected": rejected,
        "voiced_rate_before": rates(before),
        "voiced_rate_after": rates(after),
        "top_moves": top[:top_n],
    }


def format_report(rep: dict) -> str:
    lines = [
        f"utterances: {rep['num_utterances']}  threshold: {rep['threshold_db']:.2f} dB ({rep['threshold_method']})",
        f"guard rejected boundaries: {rep['guard_rejected']}",
        "moves [ms]: type n zero% median p10 p90 |p90| |p99| |max| >100ms",
    ]
    rows = dict(rep["moves_ms"])
    if rep["moves_ms_all"]:
        rows["all"] = rep["moves_ms_all"]
    for t, s in rows.items():
        lines.append(
            f"  {t:4s} {s['n']:6d} {s['zero_pct']:5.1f} {s['median']:6.1f} {s['p10']:6.1f} "
            f"{s['p90']:6.1f} {s['abs_p90']:6.1f} {s['abs_p99']:6.1f} {s['abs_max']:6.1f} {s['over_100ms']:5d}"
        )
    lines.append("voiced rate % (mean length ms): before -> after")
    for g, b in rep["voiced_rate_before"].items():
        a = rep["voiced_rate_after"][g]
        lines.append(
            f"  {g:12s} {b['voiced_pct']:5.1f} -> {a['voiced_pct']:5.1f}  ({b['mean_ms']:.0f} -> {a['mean_ms']:.0f})"
        )
    lines.append("top moves:")
    lines += [
        f"  {m['move_ms']:+7.1f} ms {m['type']} {m['phones']:8s} {m['utt']} @ {m['time_s']:.3f} s"
        for m in rep["top_moves"]
    ]
    return "\n".join(lines)


# --- DB -----------------------------------------------------------------------


def _map(fn: Callable, args: list[tuple], num_workers: int) -> list:
    if num_workers > 1 and len(args) > 1:
        with ProcessPoolExecutor(min(num_workers, len(args))) as ex:
            return list(ex.map(fn, *zip(*args, strict=True)))
    return [fn(*a) for a in args]


def refine_db(
    wav_paths: Sequence[str | Path],
    lab_paths: Sequence[str | Path],
    out_dir: str | Path | None = None,
    cfg: RefineConfig | None = None,
    fit: FitConfig | None = None,
    pitch_lab_paths: Sequence[str | Path] | None = None,
    threshold: float | None = None,
    num_workers: int = 1,
    top_n: int = 20,
    fit_json: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict:
    """Fit the F0 margin / HNR threshold, refine all labels of a DB and report.

    ``out_dir`` None: dry-run. ``pitch_lab_paths``: full-context labels with the
    notes (same phonemes as ``lab_paths``; default: ``lab_paths``). The fit (on the
    original labels) is written to ``fit_json`` in the ``llsm_fit_json`` format.
    ``cache_dir``: per-song F0 / HNR for the acoustic features (see ``analyze``).
    """
    import tempfile

    from nnsvs import llsm

    cfg, fit = cfg or RefineConfig(), fit or FitConfig()
    labels = [Label.load(p) for p in lab_paths]
    pitch_labels = [Label.load(p) for p in pitch_lab_paths or lab_paths]
    notes = []
    for p, lab, pl in zip(lab_paths, labels, pitch_labels, strict=True):
        if len(pl.texts) != len(lab.texts):
            raise ValueError(f"{p}: phonemes differ from its pitch label")
        notes.append(frame_notes(lab, note_pitches(pl.texts), cfg))
    gb = GB_PER_SONG_CHUNKED if fit.chunked(False) else GB_PER_SONG
    workers = limit_workers(num_workers, gb)
    names = [Path(p).stem for p in lab_paths]
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    feat_caches = [
        None if cache_dir is None else Path(cache_dir) / f"{name}.npz" for name in names
    ]
    # the resampled waveforms of the 1st pass are reused by the 2nd pass (on disk:
    # the default temp dir may be in memory)
    work = cache_dir or (Path(fit_json).parent if fit_json else None) or out_dir
    with tempfile.TemporaryDirectory(prefix=".label_refine_", dir=work or ".") as tmp:
        wav_caches = [Path(tmp) / f"{i}.npy" for i in range(len(names))]
        semis = _map(
            scan_semitones,
            list(zip(wav_paths, notes, [fit] * len(names), wav_caches, strict=True)),
            workers,
        )
        margin = llsm.fit_f0_margin(np.concatenate(semis), *fit.margin_percentile)
        feats = _map(
            analyze,
            [
                (w, n, margin, fit, wc, fc)
                for w, n, wc, fc in zip(
                    wav_paths, notes, wav_caches, feat_caches, strict=True
                )
            ],
            workers,
        )
    stats = [
        fit_stats(lab, f, s, cfg)
        for lab, f, s in zip(labels, feats, semis, strict=True)
    ]
    params = llsm.fit_vuv_params(
        stats, fit.vuv_percentile, fit.threshold_method, fit.margin_percentile
    )
    params |= {
        "source": "nnsvs.label_refine",
        "f0_scan_method": fit.f0_scan_method,
        "harvest_chunk": fit.harvest_chunk,
    }
    if fit_json is not None:
        Path(fit_json).parent.mkdir(parents=True, exist_ok=True)
        Path(fit_json).write_text(json.dumps(params, indent=2))
    method = "given"
    if threshold is None:
        th = params["vuv_hnr_threshold"]
        if not isinstance(th, float):
            raise ValueError("no voiced vowel frames: cannot fit the HNR threshold")
        threshold, method = th, str(params["vuv_threshold_method"])
    results = [
        refine_utterance(lab, f["hnr"], f["energy"], threshold, cfg)
        for lab, f in zip(labels, feats, strict=True)
    ]
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for p, lab, r in zip(lab_paths, labels, results, strict=True):
            apply_boundaries(lab, r["p0"], r["p1"], cfg).save(
                Path(out_dir) / Path(p).name
            )
    rep = make_report(
        names, labels, [f["hnr"] for f in feats], results, threshold, method, cfg, top_n
    )
    rep["fit"] = params
    rep["num_workers"] = workers
    return rep
