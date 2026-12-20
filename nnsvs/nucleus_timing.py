"""Nucleus timing: one phoneme-level model that replaces time-lag + duration models.

Each phoneme has one target defined by its role in the note:

* C (phonemes before the nucleus, e.g. consonants): log duration [log ms]
  (``log_consonant``; duration [ms] for older data without it)
* N (nucleus; the first vowel of the note, or the first phoneme of a note without
  vowels such as a rest): onset - score note onset [ms]
* T (trailing phonemes after the nucleus): duration / (note segment end - nucleus
  onset), where the note segment ends at the start of the next note's first phoneme

Targets are normalized role-wise (``role_stats``) so that a single output dimension
(Laplace [mu, log b] by default, or MDN) models all roles. The role is given to the model as a one-hot input.
Phoneme types are read from the context prefix of jp_dev-style labels (``v@`` ...).
"""

import copy
import json
from itertools import pairwise
from pathlib import Path

import hydra
import joblib
import numpy as np
import torch
from nnmnkwii.frontend import merlin as fe
from nnmnkwii.io import hts
from nnmnkwii.preprocessing.f0 import interp1d
from omegaconf import OmegaConf

from nnsvs.base import BaseModel, PredictionType
from nnsvs.gen import _MIN_MAX_SCALERS, InScaler, OutScaler, _midi_to_hz
from nnsvs.io.hts import get_note_indices, get_pitch_indices
from nnsvs.mdn import mdn_get_most_probable_sigma_and_mu
from nnsvs.nucleus_refine import note_features, refine_offsets
from nnsvs.score_features import append_score_features, check_input_dim, model_names

ROLE_C, ROLE_N, ROLE_T = 0, 1, 2
MS = 1e4  # 100 ns units per ms
MIN_CONSONANT_MS = 1.0  # floor of C durations before log


def get_roles(labels: hts.HTSLabelFile) -> tuple[list[int], np.ndarray]:
    """Return note start indices and the role (C/N/T) of each phoneme."""
    note_indices = get_note_indices(labels)
    roles = np.full(len(labels), ROLE_T)
    for a, b in pairwise([*note_indices, len(labels)]):
        kinds = [ctx.split("@", 1)[0] for ctx in labels.contexts[a:b]]
        n = next((i for i, k in enumerate(kinds) if k == "v"), 0)
        roles[a : a + n] = ROLE_C
        roles[a + n] = ROLE_N
    return note_indices, roles


def _notes(note_indices: list[int], roles: np.ndarray) -> list[tuple[int, int, int]]:
    """(start, nucleus, end) phoneme indices of each note."""
    bounds = pairwise([*note_indices, len(roles)])
    return [(a, a + int(np.argmax(roles[a:b] == ROLE_N)), b) for a, b in bounds]


def extract_targets(
    score_starts: np.ndarray,
    gt_starts: np.ndarray,
    end_time: float,
    note_indices: list[int],
    roles: np.ndarray,
    log_consonant: bool = True,
) -> np.ndarray:
    """Compute per-phoneme targets (log ms / ms / fraction) from ground-truth timings.

    Args:
        score_starts: score start time of each phoneme (= note onset) [100 ns]
        gt_starts: ground-truth start time of each phoneme [100 ns]
        end_time: end time of the utterance [100 ns]
        note_indices: note start indices
        roles: role of each phoneme
        log_consonant: C targets are log durations [log ms] (False: durations [ms])

    """
    g = np.append(gt_starts, end_time).astype(np.float64)
    y = np.zeros(len(roles))
    for a, n, b in _notes(note_indices, roles):
        y[a:n] = np.diff(g[a : n + 1]) / MS
        y[n] = (g[n] - score_starts[n]) / MS
        y[n + 1 : b] = np.diff(g[n + 1 : b + 1]) / max(g[b] - g[n], 1.0)
    if log_consonant:
        c = roles == ROLE_C
        y[c] = np.log(np.maximum(y[c], MIN_CONSONANT_MS))
    return y


def consonant_ratio(
    score_starts: np.ndarray,
    starts: np.ndarray,
    note_indices: list[int],
    roles: np.ndarray,
) -> np.ndarray:
    """Total C duration of each note / previous note's score length (notes with C)."""
    r = []
    for k, (a, n, _) in enumerate(_notes(note_indices, roles)):
        if k > 0 and n > a:
            r.append(
                (starts[n] - starts[a])
                / (score_starts[a] - score_starts[note_indices[k - 1]])
            )
    return np.array(r)


def reconstruct_start_times(
    score_starts: np.ndarray,
    end_time: float,
    note_indices: list[int],
    roles: np.ndarray,
    y: np.ndarray,
    max_consonant_ratio: float | None = None,
    max_trailing_ratio: float = 0.9,
    frame_period: float = 5,
) -> np.ndarray:
    """Convert per-phoneme values (C in ms; see :func:`extract_targets`) to start times.

    Nucleus onset = note onset + N offset; C phonemes precede it with their
    durations; T phonemes split the span from the nucleus onset to the next note's
    first phoneme start. Boundaries are rounded to frames and made strictly
    increasing (every phoneme gets >= 1 frame).

    Args:
        max_consonant_ratio: total C duration of a note is limited to this ratio of
            the previous note's score length (None: no limit)
        max_trailing_ratio: limit of the summed T fractions of a note

    Returns:
        start times [100 ns]

    """
    notes = _notes(note_indices, roles)
    t = np.zeros(len(roles))
    for k, (a, n, _) in enumerate(notes):
        t[n] = score_starts[n] + y[n] * MS
        c = np.maximum(y[a:n], 0.0) * MS
        if max_consonant_ratio is not None and k > 0 and c.sum() > 0:
            limit = max_consonant_ratio * (
                score_starts[a] - score_starts[notes[k - 1][0]]
            )
            c *= min(1.0, max(limit, 0.0) / c.sum())
        t[a:n] = t[n] - np.cumsum(c[::-1])[::-1]
    for _, n, b in notes:
        if b > n + 1:
            seg_end = t[b] if b < len(t) else end_time
            f = np.maximum(y[n + 1 : b], 0.0)
            f *= min(1.0, max_trailing_ratio / max(f.sum(), 1e-8))
            t[n + 1 : b] = seg_end - (seg_end - t[n]) * np.cumsum(f[::-1])[::-1]

    # frame grid, fixed utterance start/end, strictly increasing boundaries
    shift = frame_period * MS
    fr = np.round(t / shift).astype(np.int64)
    fr[0] = round(score_starts[0] / shift)
    last = round(end_time / shift)
    for i in range(1, len(fr)):
        fr[i] = max(fr[i], fr[i - 1] + 1)
    for i in range(len(fr) - 1, 0, -1):
        fr[i] = min(fr[i], (fr[i + 1] if i + 1 < len(fr) else last) - 1)
    return fr * int(shift)


def shrink_to_score(mu: np.ndarray, sigma: np.ndarray, tau: float | None) -> np.ndarray:
    """Posterior mean under prior N(0, tau^2) on the N offset (beat snapping).

    ``mu * tau^2 / (tau^2 + sigma^2)``; tau=None or inf disables it.
    """
    if tau is None or np.isinf(tau):
        return mu
    return mu * tau**2 / (tau**2 + sigma**2)


def nucleus_timing_features(
    labels: hts.HTSLabelFile,
    binary_dict: dict,
    numeric_dict: dict,
    log_f0_conditioning: bool = True,
    frame_period: float = 5,
    score_features: list[str] | None = None,
) -> np.ndarray:
    """Phoneme-level input features.

    Duration-model linguistic features + role one-hot (3) + previous / next note
    score lengths [s] (the question set has no previous-note length) + optional
    numeric score features (:mod:`nnsvs.score_features`).
    """
    x = fe.linguistic_features(
        labels,
        binary_dict,
        numeric_dict,
        add_frame_features=False,
        subphone_features=None,
        frame_shift=int(frame_period * MS),
    )
    if log_f0_conditioning:
        for idx in get_pitch_indices(binary_dict, numeric_dict):
            x[:, idx] = interp1d(_midi_to_hz(x, idx, True), kind="slinear")
    note_indices, roles = get_roles(labels)
    bounds = [*note_indices, len(labels)]
    starts = np.asarray(labels.start_times, dtype=np.float64)
    note_len = np.diff(np.append(starts[note_indices], labels.end_times[-1])) / 1e7
    prev_len = np.zeros(len(labels))
    next_len = np.zeros(len(labels))
    for k, (a, b) in enumerate(pairwise(bounds)):
        prev_len[a:b] = note_len[k - 1] if k > 0 else 0.0
        next_len[a:b] = note_len[k + 1] if k + 1 < len(note_len) else 0.0
    extra = np.column_stack([np.eye(3)[roles], prev_len, next_len])
    x = np.hstack([x, extra])
    return append_score_features(x, score_features or [], labels).astype(np.float32)


def mdn_point(
    log_pi: torch.Tensor, log_sigma: torch.Tensor, mu: torch.Tensor, point: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Point estimate and std of a 1-dim MDN output.

    Args:
        log_pi: (B, T, G)
        log_sigma: (B, T, G, 1)
        mu: (B, T, G, 1)
        point: ``top`` (mean of the most probable component; nnsvs default),
            ``median`` (mixture median; minimizes the expected absolute error) or
            ``mean`` (mixture mean)

    Returns:
        point estimate (B, T, 1) and the std of the most probable component (B, T, 1)

    """
    sigma, top = mdn_get_most_probable_sigma_and_mu(log_pi, log_sigma, mu)
    pi, s, m = log_pi.exp()[..., None], log_sigma.exp(), mu
    if point == "top":
        return top, sigma
    if point == "mean":
        return (pi * m).sum(2), sigma
    if point != "median":
        raise ValueError(f"unknown point estimate: {point}")
    lo, hi = (m - 8 * s).amin(2), (m + 8 * s).amax(2)
    for _ in range(40):  # bisection on the mixture CDF
        mid = (lo + hi) / 2
        cdf = (pi * 0.5 * (1 + torch.erf((mid[:, :, None] - m) / (s * 2**0.5)))).sum(2)
        lo, hi = torch.where(cdf < 0.5, mid, lo), torch.where(cdf < 0.5, hi, mid)
    return (lo + hi) / 2, sigma


@torch.no_grad()
def predict_nucleus_values(
    device: torch.device | str,
    labels: hts.HTSLabelFile,
    binary_dict: dict,
    numeric_dict: dict,
    model: BaseModel,
    in_scaler: InScaler,
    out_scaler: OutScaler,
    role_stats: dict,
    point: str = "median",
    log_f0_conditioning: bool = True,
    force_clip_input_features: bool = True,
    frame_period: float = 5,
    score_features: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """First-stage per-phoneme values (see :func:`extract_targets`).

    Returns:
        values y (C converted to ms / ms / fraction), their std (in the target domain) (None for plain regression) and the note
        pitch of each phoneme [semitones] (previous / current / next note)

    """
    _, roles = get_roles(labels)
    raw = nucleus_timing_features(
        labels,
        binary_dict,
        numeric_dict,
        log_f0_conditioning,
        frame_period,
        score_features,
    )
    check_input_dim(raw, in_scaler, score_features or [])
    pitch = get_pitch_indices(binary_dict, numeric_dict)
    semitone = raw[:, pitch]
    if log_f0_conditioning:
        semitone = 12 * np.log2(np.maximum(np.exp(semitone), 1.0))
    x = in_scaler.transform(raw)
    if force_clip_input_features and isinstance(in_scaler, _MIN_MAX_SCALERS):
        keep = [i for i in range(x.shape[1]) if i not in pitch]
        x[:, keep] = np.clip(x[:, keep], *in_scaler.feature_range)
    xt = torch.from_numpy(x).float().unsqueeze(0).to(device)

    mean = np.asarray(role_stats["mean"])[roles]
    std = np.asarray(role_stats["std"])[roles]
    if model.prediction_type() == PredictionType.PROBABILISTIC:
        log_pi, log_sigma, mu = model(xt, [xt.shape[1]])
        mu, sigma = mdn_point(log_pi, log_sigma, mu, point)
        sigma = sigma.squeeze(0).cpu().numpy()[:, 0] * np.sqrt(out_scaler.var_[0])
        sigma = sigma * std
    else:
        mu, sigma = model.inference(xt, [xt.shape[1]]), None
        if mu.shape[-1] == 2:  # Laplace output [mu, log b] (feats_criterion: laplace)
            mu, log_b = mu.chunk(2, dim=-1)
            # std of the Laplace distribution (sqrt(2) b), used by tau
            sigma = 2**0.5 * log_b.exp().squeeze(0).cpu().numpy()[:, 0]
            sigma = sigma * np.sqrt(out_scaler.var_[0]) * std
    y = out_scaler.inverse_transform(mu.squeeze(0).cpu().numpy())[:, 0] * std + mean
    if role_stats.get("log_consonant", False):  # exp(median of log) = median
        y[roles == ROLE_C] = np.exp(y[roles == ROLE_C])
    return y, sigma, semitone


def predict_nucleus_timing(
    device: torch.device | str,
    labels: hts.HTSLabelFile,
    binary_dict: dict,
    numeric_dict: dict,
    model: BaseModel,
    in_scaler: InScaler,
    out_scaler: OutScaler,
    role_stats: dict,
    tau: float | None = None,
    max_consonant_ratio: float | None = None,
    point: str = "median",
    refiner: torch.nn.Module | None = None,
    log_f0_conditioning: bool = True,
    force_clip_input_features: bool = True,
    frame_period: float = 5,
    score_features: list[str] | None = None,
) -> hts.HTSLabelFile:
    """Predict phoneme timings from score labels (replaces ``predict_timing``).

    Args:
        role_stats: ``{"mean": [C, N, T], "std": [C, N, T]}`` of the raw targets;
            ``"log_consonant": true`` if C targets are log durations
        tau: std of the prior on N offsets [ms] centred on the score note onset
            (None: off). Needs an MDN or Laplace model.
        max_consonant_ratio: see :func:`reconstruct_start_times`
        point: MDN point estimate (see :func:`mdn_point`)
        refiner: optional second-stage note context model
            (:class:`nnsvs.nucleus_refine.NoteRefiner`) that corrects the N offsets
            of sung notes before ``tau``

    Returns:
        labels with predicted start/end times

    """
    shift = int(frame_period * MS)
    labels = copy.deepcopy(labels)
    labels.frame_shift = shift
    note_indices, roles = get_roles(labels)
    y, sigma, semitone = predict_nucleus_values(
        device,
        labels,
        binary_dict,
        numeric_dict,
        model,
        in_scaler,
        out_scaler,
        role_stats,
        point,
        log_f0_conditioning,
        force_clip_input_features,
        frame_period,
        score_features,
    )
    starts = np.asarray(labels.start_times, dtype=np.float64)
    if refiner is not None:
        notes = _notes(note_indices, roles)
        sung = np.array([labels.contexts[n].startswith("v@") for _, n, _ in notes])
        f = note_features(notes, sung, y, sigma, starts, labels.end_times[-1], semitone)
        nuclei = np.array([n for _, n, _ in notes])
        y[nuclei[sung]] += refine_offsets(refiner, f, device)[sung]
    if tau is not None:
        if sigma is None:
            raise ValueError("tau requires an MDN or Laplace model")
        is_n = roles == ROLE_N
        y[is_n] = shrink_to_score(y[is_n], sigma[is_n], tau)

    starts = reconstruct_start_times(
        starts,
        labels.end_times[-1],
        note_indices,
        roles,
        y,
        max_consonant_ratio=max_consonant_ratio,
        frame_period=frame_period,
    )
    end = round(labels.end_times[-1] / shift) * shift
    labels.start_times = list(starts)
    labels.end_times = [*starts[1:], end]
    return labels


def load_nucleus_timing(
    exp_dir: str | Path,
    checkpoint: str = "latest.pth",
    device: torch.device | str = "cpu",
) -> dict:
    """Load model, scalers and role stats from an exp dir (``run_nucleus_timing.sh``).

    Returns:
        keyword arguments for :func:`predict_nucleus_timing`

    """
    exp_dir = Path(exp_dir)
    config = OmegaConf.load(exp_dir / "model.yaml")
    model = hydra.utils.instantiate(config.netG).to(device)
    state = torch.load(exp_dir / checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    return {
        "model": model.eval(),
        "in_scaler": joblib.load(exp_dir / "in_nucleus_timing_scaler.joblib"),
        "out_scaler": joblib.load(exp_dir / "out_nucleus_timing_scaler.joblib"),
        "role_stats": json.loads(
            (exp_dir / "out_nucleus_timing_role_stats.json").read_text()
        ),
        "score_features": model_names(config),
    }
