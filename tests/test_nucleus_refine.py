from math import erf

import numpy as np
import torch

from nnsvs.nucleus_refine import FEATURES, NoteRefiner, note_features, refine_offsets
from nnsvs.nucleus_timing import mdn_point


def test_mdn_point() -> None:
    # spike at 0 (weight 0.4) + wide component at -1 (weight 0.6, the "top" one)
    log_pi = torch.log(torch.tensor([[[0.4, 0.6]]]))
    log_sigma = torch.log(torch.tensor([[[[0.05], [2.0]]]]))
    mu = torch.tensor([[[[0.0], [-1.0]]]])
    top, sigma = mdn_point(log_pi, log_sigma, mu, "top")
    assert float(top) == -1.0 and abs(float(sigma) - 2.0) < 1e-6
    assert abs(float(mdn_point(log_pi, log_sigma, mu, "mean")[0]) + 0.6) < 1e-6
    med = float(mdn_point(log_pi, log_sigma, mu, "median")[0])
    # P(x < med) = 0.5 for the mixture
    cdf = 0.4 * 0.5 * (1 + erf(med / 0.05 / 2**0.5)) + 0.6 * 0.5 * (
        1 + erf((med + 1) / 2.0 / 2**0.5)
    )
    assert abs(cdf - 0.5) < 1e-4 and -1.0 < med < 0.0


def test_refiner_starts_at_zero() -> None:
    notes = [(0, 0, 1), (1, 2, 3), (3, 3, 4)]  # rest, CV, V
    y = np.array([0.0, 60.0, 15.0, -5.0])
    starts = np.array([0, 1e6, 1e6, 3e6])
    semitone = np.array([[0, 0, 60], [0, 60, 62], [0, 60, 62], [60, 62, 0]], float)
    sung = np.array([False, True, True])
    f = note_features(notes, sung, y, None, starts, 5e6, semitone)
    assert f.shape == (3, len(FEATURES))
    np.testing.assert_allclose(f[1, :5], [15 / 50, 0, 0.6, 1, 1], rtol=1e-6)
    np.testing.assert_allclose(f[1, 6:], [0.0, 2 / 12], rtol=1e-6)
    model = NoteRefiner(max_correction=10.0)
    np.testing.assert_array_equal(refine_offsets(model, f), 0.0)
    torch.nn.init.constant_(model.out.bias, 100.0)
    assert np.allclose(refine_offsets(model, f), 10.0)  # bounded


def test_laplace_train_step() -> None:
    from nnsvs.bin.train import train_step
    from nnsvs.model import VariancePredictor
    from nnsvs.util import PyTorchStandardScaler

    torch.manual_seed(0)
    model = VariancePredictor(in_dim=4, out_dim=2, hidden_dim=8, num_layers=1)
    opt = torch.optim.Adam(model.parameters())
    x, y = torch.randn(2, 5, 4), torch.randn(2, 5, 1)
    scaler = PyTorchStandardScaler(torch.zeros(1), torch.ones(1))
    loss, _ = train_step(
        model, opt, None, False, x, y, torch.tensor([5, 3]), scaler, "laplace"
    )
    mu, log_b = model(x).chunk(2, dim=-1)
    nll = (y - mu).abs() * torch.exp(-log_b) + log_b
    mask = torch.tensor([[1] * 5, [1] * 3 + [0] * 2], dtype=torch.bool)[..., None]
    assert torch.allclose(loss, nll.masked_select(mask).mean())
