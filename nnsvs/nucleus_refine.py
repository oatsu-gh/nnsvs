"""Second stage of nucleus timing: note-context refinement of vowel onsets.

A small bidirectional GRU over the notes of an utterance predicts a correction [ms]
of each sung note's N offset (vowel onset - note onset) from the frozen first-stage
prediction (point estimate, sigma) and the note context. It is trained on the
first-stage residuals (``nnsvs/bin/train_nucleus_refine.py``). To avoid
over-correction the output layer starts at zero (= first stage only), the model is
small with dropout, the correction is bounded by ``max_correction`` and the
checkpoint with the best dev loss (possibly the initial one) is kept.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

MS = 1e4  # 100 ns units per ms
FEATURES = [
    "n_offset",  # first-stage N offset / 50 ms (clipped)
    "sigma",  # its std / 50 ms
    "consonant",  # first-stage total C duration / 100 ms
    "has_consonant",
    "sung",  # nucleus is a vowel (not a rest etc.)
    "log_length",  # log score note length [s]
    "dpitch_prev",  # pitch - previous note pitch [octaves]
    "dpitch_next",  # next note pitch - pitch [octaves]
]


class NoteRefiner(nn.Module):
    """Bidirectional GRU: note features (B, K, F) -> N offset correction (B, K) [ms]."""

    def __init__(
        self,
        in_dim: int = len(FEATURES),
        hidden_dim: int = 16,
        num_layers: int = 1,
        dropout: float = 0.3,
        max_correction: float = 40.0,
    ) -> None:
        super().__init__()
        self.max_correction = max_correction
        self.drop = nn.Dropout(dropout)
        self.rnn = nn.GRU(
            in_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out = nn.Linear(2 * hidden_dim, 1)
        nn.init.zeros_(self.out.weight)  # start from "no correction"
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(
            self.drop(x), lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = pad_packed_sequence(self.rnn(packed)[0], batch_first=True)
        return self.max_correction * torch.tanh(self.out(self.drop(h)).squeeze(-1))


def note_features(
    notes: list[tuple[int, int, int]],
    sung: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray | None,
    score_starts: np.ndarray,
    end_time: float,
    semitone: np.ndarray,
) -> np.ndarray:
    """Note-level input features (see ``FEATURES``).

    Args:
        notes: (start, nucleus, end) phoneme indices of each note
        sung: whether the nucleus of each note is a vowel
        y: first-stage per-phoneme values (ms / ms / fraction)
        sigma: first-stage std (None: zeros)
        score_starts: score start time of each phoneme [100 ns]
        end_time: utterance end time [100 ns]
        semitone: (previous, current, next) note pitch of each phoneme [semitones]

    Returns:
        (K, F) float32 array

    """
    onsets = np.append(score_starts[[a for a, _, _ in notes]], end_time)
    f = np.zeros((len(notes), len(FEATURES)), dtype=np.float32)
    for k, (a, n, _) in enumerate(notes):
        p, c, nx = semitone[n]
        f[k] = [
            np.clip(y[n] / 50, -4, 4),
            0.0 if sigma is None else min(sigma[n] / 50, 4),
            np.maximum(y[a:n], 0).sum() / 100,
            float(n > a),
            float(sung[k]),
            np.log(max(onsets[k + 1] - onsets[k], 1e5) / 1e7),
            (c - p) / 12 if p > 0 and c > 0 else 0.0,
            (nx - c) / 12 if nx > 0 and c > 0 else 0.0,
        ]
    return f


@torch.no_grad()
def refine_offsets(
    refiner: nn.Module, feats: np.ndarray, device: torch.device | str = "cpu"
) -> np.ndarray:
    """Correction [ms] of each note's N offset."""
    x = torch.from_numpy(feats).float().unsqueeze(0).to(device)
    return refiner.eval()(x, torch.tensor([len(feats)]))[0].cpu().numpy()


def load_nucleus_refine(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """Load a refiner saved by ``train_nucleus_refine.py``.

    Returns:
        ``{"refiner": NoteRefiner, "point": str}``: extra keyword arguments for
        :func:`nnsvs.nucleus_timing.predict_nucleus_timing`

    """
    path = Path(path)
    if path.is_dir():
        path = path / "model.pth"
    state = torch.load(path, map_location=device, weights_only=False)
    model = NoteRefiner(**state["config"]).to(device)
    model.load_state_dict(state["state_dict"])
    return {"refiner": model.eval(), "point": state["point"]}
