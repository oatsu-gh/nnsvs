"""Numeric score features computed from the times of score labels (default off).

The HTS labels (and hed) are unchanged. Each feature is computed per note from the
score label times and appended to the linguistic features of every phoneme (frame)
of the note. Notes are the runs of phonemes with the same start time, as in score
labels (``nnsvs.io.hts.get_note_indices``); rests (``pau`` / ``sil``) are notes too.

Features (``SCORE_FEATURES``):

* ``log_len`` / ``log_prev_len`` / ``log_next_len``: log note length [s] of the
  current / previous / next note (0 if there is no such note)
* ``phrase_pos``: note onset - phrase start [s] (0 for rests)
* ``phrase_remain``: phrase end - note onset [s] (0 for rests)

A phrase is a run of non-rest notes. The setting is a preset name (``note_v1``), a
comma separated string or a list of names; ``null`` (or empty) disables it.
The data preparation saves the setting as ``score_features.yaml`` in the input feature
dir; the training copies it to ``model.yaml`` and the inference reads it from there.
"""

from pathlib import Path

import numpy as np
from nnmnkwii.io import hts
from omegaconf import DictConfig, ListConfig, OmegaConf

from nnsvs.io.hts import get_note_indices

SCORE_FEATURES = (
    "log_len",
    "log_prev_len",
    "log_next_len",
    "phrase_pos",
    "phrase_remain",
)
PRESETS = {"note_v1": SCORE_FEATURES}
SIDECAR = "score_features.yaml"
MIN_LEN = 1e-3  # [s] floor before log


def resolve(spec: object) -> list[str]:
    """Feature names of a setting (preset, comma separated string or list)."""
    if spec is None or spec in ("", "none", "null", False):
        return []
    if isinstance(spec, str):
        names = list(PRESETS.get(spec, [s.strip() for s in spec.split(",")]))
    elif isinstance(spec, (list, tuple, ListConfig)):
        names = [str(s) for s in spec]
    else:
        raise ValueError(f"invalid score_features: {spec!r}")
    unknown = [n for n in names if n not in SCORE_FEATURES]
    if unknown:
        raise ValueError(f"unknown score features: {unknown} (known: {SCORE_FEATURES})")
    return names


def _is_rest(context: str) -> bool:
    if "@" in context:
        return "-sil+" in context or "-pau+" in context
    return context in ("sil", "pau")


def note_score_features(score_labels: hts.HTSLabelFile, names: list[str]) -> np.ndarray:
    """Per-phoneme (row) features of score labels: (N, len(names))."""
    starts = np.asarray(score_labels.start_times, dtype=np.float64) / 1e7
    end = float(score_labels.end_times[-1]) / 1e7
    note_idx = get_note_indices(score_labels)
    onset = starts[note_idx]
    log_len = np.log(np.maximum(np.diff(np.append(onset, end)), MIN_LEN))
    rest = np.array([_is_rest(score_labels.contexts[i]) for i in note_idx])

    # phrase start / end time of each note
    n = len(note_idx)
    p_start, p_end = np.zeros(n), np.zeros(n)
    k = 0
    while k < n:
        if rest[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and not rest[j + 1]:
            j += 1
        p_start[k : j + 1] = onset[k]
        p_end[k : j + 1] = onset[j + 1] if j + 1 < n else end
        k = j + 1

    table = {
        "log_len": log_len,
        "log_prev_len": np.concatenate([[0.0], log_len[:-1]]),
        "log_next_len": np.concatenate([log_len[1:], [0.0]]),
        "phrase_pos": np.where(rest, 0.0, onset - p_start),
        "phrase_remain": np.where(rest, 0.0, p_end - onset),
    }
    per_note = np.column_stack([table[name] for name in names])
    reps = np.diff([*note_idx, len(score_labels)])
    return np.repeat(per_note, reps, axis=0)


def score_features(
    score_labels: hts.HTSLabelFile,
    names: list[str],
    labels: hts.HTSLabelFile | None = None,
    frame_shift: int | None = None,
) -> np.ndarray:
    """Score features per phoneme, or per frame of ``labels`` if ``frame_shift``.

    Args:
        score_labels: score labels (note timing)
        names: feature names (see :func:`resolve`)
        labels: labels with the same phonemes as ``score_labels`` whose durations
            give the frames (aligned or predicted); default ``score_labels``
        frame_shift: frame shift [100 ns] for frame-level features (None: phonemes)

    """
    feats = note_score_features(score_labels, names)
    if frame_shift is None:
        return feats.astype(np.float32)
    labels = score_labels if labels is None else labels
    if len(labels) != len(score_labels):
        raise ValueError(
            f"score/target labels differ in length: {len(score_labels)} != {len(labels)}"
        )
    # same frame counting as nnmnkwii.frontend.merlin.linguistic_features
    s = np.asarray(labels.start_times, dtype=np.int64) // frame_shift
    e = np.asarray(labels.end_times, dtype=np.int64) // frame_shift
    return np.repeat(feats, e - s, axis=0).astype(np.float32)


def append_score_features(
    x: np.ndarray,
    names: list[str],
    score_labels: hts.HTSLabelFile,
    labels: hts.HTSLabelFile | None = None,
    frame_shift: int | None = None,
) -> np.ndarray:
    """Append score features to linguistic features ``x`` (no-op if ``names`` is empty)."""
    if not names:
        return x
    f = score_features(score_labels, names, labels, frame_shift)
    if len(f) != len(x):
        raise ValueError(f"score features have {len(f)} rows, linguistic {len(x)}")
    return np.hstack([x, f.astype(x.dtype)])


def save_sidecar(feat_dir: str | Path, names: list[str]) -> None:
    """Record the setting in an input feature dir (removes a stale one if disabled)."""
    path = Path(feat_dir) / SIDECAR
    if names:
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save({"score_features": names}, path)
    else:
        path.unlink(missing_ok=True)


def load_sidecar(feat_dir: str | Path) -> list[str]:
    """Setting recorded by :func:`save_sidecar` ([] if none)."""
    path = Path(feat_dir) / SIDECAR
    if not path.exists():
        return []
    config = OmegaConf.load(path)
    if not isinstance(config, DictConfig):
        raise ValueError(f"invalid {path}")
    return resolve(config.get("score_features"))


def sync_model_config(model_config: DictConfig, in_dir: str | Path) -> list[str]:
    """Check the model config against the training data and record the setting.

    The data setting (:func:`load_sidecar`) is written to ``model_config.score_features``
    (saved in ``model.yaml``). Raises if the model config sets a different one.
    """
    data = load_sidecar(in_dir)
    model = model_config.get("score_features")
    if model is not None and resolve(model) != data:
        raise ValueError(
            f"score_features mismatch: model config {resolve(model)}, data {data} ({in_dir})"
        )
    if data:
        OmegaConf.set_struct(model_config, False)
        model_config.score_features = data
    return data


def check_input_dim(x: np.ndarray, scaler: object, names: list[str]) -> None:
    """Raise if the inference features do not match the input scaler (training)."""
    scale = getattr(scaler, "scale_", None)
    if scale is not None and len(scale) != x.shape[-1]:
        raise ValueError(
            f"input dim {x.shape[-1]} (score_features={names}) != "
            f"training input dim {len(scale)}: score_features differ between "
            "training and inference"
        )


def model_names(config: DictConfig | ListConfig | None) -> list[str]:
    """Score feature names saved in a model config (``model.yaml``)."""
    if not isinstance(config, DictConfig):
        return []
    return resolve(config.get("score_features"))
