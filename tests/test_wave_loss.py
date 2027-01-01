"""Slow part that is hidden from the losses on the waveform"""

import torch

from nnsvs.wave_loss import slow_part


def test_slow_part_removes_the_level_and_keeps_fast_movements() -> None:
    weight = torch.ones(1, 200, 1)
    weight[0, 150:] = 0
    error = torch.full((1, 200, 3), 0.7)
    rest = error - slow_part(error, weight, 21)
    assert rest[0, :150].abs().max() < 1e-5

    error = torch.zeros(1, 200, 3)
    error[:, 50:54] = 1
    rest = error - slow_part(error, weight, 21)
    assert rest[0, 50:54].min() > 0.8
    assert rest[0, 54:].max() < 1e-5


def test_slow_part_ignores_frames_of_weight_zero() -> None:
    weight = torch.ones(1, 100, 1)
    weight[0, 40:50] = 0
    error = torch.where(weight > 0, 1.0, 99.0)
    out = slow_part(error, weight, 21)
    assert torch.allclose(out, torch.ones_like(out))


def test_no_gradient_for_a_uniform_level() -> None:
    weight = torch.ones(1, 200, 1)
    x = torch.randn(1, 200, 2, requires_grad=True)
    segment = (x - slow_part(x, weight, 21))[:, 50:150]
    grad = torch.autograd.grad((segment * torch.randn(1, 100, 2)).sum(), x)[0]
    assert grad.sum(1).abs().max() < 1e-4
