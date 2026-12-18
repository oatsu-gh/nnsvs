import pytest
import torch

from nnsvs.acoustic_models.tacotron_f0 import ResF0NonAttentiveDecoder


@pytest.mark.parametrize("prenet_layers", [0, 2])
@pytest.mark.parametrize("scaled_tanh", [True, False])
@pytest.mark.parametrize("downsample_by_conv", [True, False])
def test_fast_teacher_forcing_matches_loop(
    prenet_layers: int, scaled_tanh: bool, downsample_by_conv: bool
) -> None:
    torch.manual_seed(0)
    dec = ResF0NonAttentiveDecoder(
        in_dim=6,
        out_dim=3,
        layers=2,
        hidden_dim=8,
        prenet_layers=prenet_layers,
        prenet_hidden_dim=4,
        prenet_dropout=0.0,
        zoneout=0.0,
        reduction_factor=4,
        downsample_by_conv=downsample_by_conv,
        scaled_tanh=scaled_tanh,
        in_lf0_idx=0,
        out_lf0_idx=1,
    ).train()
    x = torch.randn(2, 16, 6)
    y = torch.randn(2, 16, 3)
    outs = []
    for fast in (False, True):
        dec.fast_teacher_forcing = fast
        out, res = dec(x, [16, 12], y)
        loss = out.square().sum() + res.square().sum()
        grads = torch.autograd.grad(loss, list(dec.parameters()))
        outs.append((out, res, grads))
    (o1, r1, g1), (o2, r2, g2) = outs
    assert o1.shape == o2.shape and r1.shape == r2.shape
    assert torch.allclose(o1, o2, atol=1e-5) and torch.allclose(r1, r2, atol=1e-5)
    for a, b in zip(g1, g2, strict=True):
        assert torch.allclose(a, b, atol=1e-4)
