from typing import Any

import pytest
import torch

from nnsvs.base import PredictionType
from nnsvs.diffsinger.denoiser import DiffNet
from nnsvs.diffsinger.diffusion import GaussianDiffusion
from nnsvs.diffsinger.fs2 import FFTBlocks, FFTBlocksEncoder
from nnsvs.model import LSTMEncoder
from nnsvs.util import init_seed

from .util import _test_model_impl


@pytest.mark.parametrize("use_pos_embed", [False, True])
def test_fftblocks(use_pos_embed: bool) -> None:
    model = FFTBlocks(16, 2, use_pos_embed=use_pos_embed)
    B = 4
    T = 100
    init_seed(B * T)
    x = torch.rand(B, T, 16)
    lengths = torch.Tensor([T] * B).long()
    y_hat = model(x, lengths)
    assert x.shape[1] == y_hat.shape[1]


@pytest.mark.parametrize("reduction_factor", [1, 4])
@pytest.mark.parametrize("downsample_by_conv", [False, True])
def test_fs2(reduction_factor: int, downsample_by_conv: bool) -> None:
    params: dict[str, Any] = {
        "in_dim": 86,
        "hidden_dim": 16,
        "out_dim": 16,
        "num_layers": 2,
        "ffn_kernel_size": 3,
        "reduction_factor": reduction_factor,
        "downsample_by_conv": downsample_by_conv,
    }
    model = FFTBlocksEncoder(**params)
    assert model.prediction_type() == PredictionType.DETERMINISTIC
    _test_model_impl(model, params["in_dim"], params["out_dim"])


def test_denoiser() -> None:
    model = DiffNet(
        in_dim=80,
        encoder_hidden_dim=12,
        residual_layers=2,
        residual_channels=4,
        dilation_cycle_length=4,
    )
    x = torch.rand(2, 1, 80, 100)
    cond = torch.rand(2, 12, 100)
    step = torch.randint(0, 100, (2,))
    y = model(x, step, cond)
    assert x.shape == y.shape


@pytest.mark.parametrize("pndm_speedup", [None])
def test_gaussian_diffusion(pndm_speedup: int | None) -> None:
    encoder = LSTMEncoder(
        in_dim=60,
        hidden_dim=2,
        out_dim=16,
        num_layers=2,
        dropout=0.5,
        init_type="none",
    )
    params: dict[str, Any] = {
        "in_dim": 60,
        "out_dim": 80,
        "denoise_fn": DiffNet(
            in_dim=80,
            encoder_hidden_dim=16,
            residual_layers=2,
            residual_channels=4,
            dilation_cycle_length=4,
        ),
        "K_step": 100,
        "betas": None,
        "pndm_speedup": pndm_speedup,
    }
    model = GaussianDiffusion(**params)
    B = 4
    T = 100
    init_seed(B * T)
    x = torch.rand(B, T, model.in_dim)
    y = torch.rand(B, T, model.out_dim)
    lengths = torch.Tensor([T] * B).long()
    encoder_outs = encoder(x, lengths)
    noise, x_recon = model(encoder_outs, lengths, y)
    assert noise.shape == y.shape
    assert x_recon.shape == y.shape

    y_hat = model.inference(encoder_outs, lengths)
    assert y_hat.shape == y.shape


@pytest.mark.parametrize("pndm_speedup", [None])
def test_gaussian_diffusion_with_encoder(pndm_speedup: int | None) -> None:
    params: dict[str, Any] = {
        "in_dim": 60,
        "out_dim": 80,
        "denoise_fn": DiffNet(
            in_dim=80,
            encoder_hidden_dim=16,
            residual_layers=2,
            residual_channels=4,
            dilation_cycle_length=4,
        ),
        "encoder": LSTMEncoder(
            in_dim=60,
            hidden_dim=2,
            out_dim=16,
            num_layers=2,
            dropout=0.5,
            init_type="none",
        ),
        "K_step": 100,
        "betas": None,
        "pndm_speedup": pndm_speedup,
    }
    model = GaussianDiffusion(**params)
    B = 4
    T = 100
    init_seed(B * T)
    x = torch.rand(B, T, model.encoder.in_dim)  # ty: ignore[invalid-argument-type, missing-union-attribute]  # encoder is an optional nn.Module

    y = torch.rand(B, T, model.out_dim)
    lengths = torch.Tensor([T] * B).long()
    noise, x_recon = model(x, lengths, y)
    assert noise.shape == y.shape
    assert x_recon.shape == y.shape

    y_hat = model.inference(x, lengths)
    assert y_hat.shape == y.shape


class _DivergingDenoiser(torch.nn.Module):
    in_dim = 3

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        return torch.full_like(x, -1e3)  # x0 estimate far above any bound


@pytest.mark.parametrize("clip_x0", [1.0, 0.4])
def test_diffusion_clip_x0(clip_x0: float) -> None:
    model = GaussianDiffusion(
        in_dim=4, out_dim=3, denoise_fn=_DivergingDenoiser(), K_step=5, clip_x0=clip_x0
    )
    y_hat = model.inference(torch.zeros(1, 7, 4))
    # the last step returns the clipped x0 estimate (in units of norm_scale)
    assert torch.allclose(y_hat, torch.full_like(y_hat, clip_x0 * model.norm_scale))


@pytest.mark.parametrize("regress_first", [False, True])
def test_grouped_diffusion(regress_first: bool) -> None:
    from nnsvs.diffsinger.grouped import GroupedDiffusion

    def fn(n: int) -> DiffNet:
        return DiffNet(
            in_dim=n,
            encoder_hidden_dim=16,
            residual_layers=2,
            residual_channels=4,
            dilation_cycle_length=4,
        )

    # non-contiguous group: dims 0 and 5-9
    groups = [[[0, 1], [5, 10]], [[1, 5]]]
    model = GroupedDiffusion(
        in_dim=20,
        out_dim=10,
        groups=groups,
        denoise_fns=[None if regress_first else fn(6), fn(4)],
        encoder=LSTMEncoder(
            in_dim=20, hidden_dim=2, out_dim=16, num_layers=1, init_type="none"
        ),
        cond_dim=16,
        regression_hidden_dim=8,
        K_step=10,
    )
    assert model.prediction_type() == PredictionType.DIFFUSION
    B, T = 2, 30
    init_seed(0)
    x = torch.rand(B, T, 20)
    y = torch.rand(B, T, 10)
    lengths = torch.Tensor([T] * B).long()
    target, pred = model(x, lengths, y)
    assert target.shape == pred.shape == y.shape
    # regression target is the features themselves
    idx = [0, 5, 6, 7, 8, 9]
    assert torch.equal(target[:, :, idx], y[:, :, idx]) == regress_first
    assert model.inference(x, lengths).shape == y.shape

    with pytest.raises(AssertionError):
        GroupedDiffusion(
            20, 10, [[[0, 5]], [[4, 10]]], [fn(5), fn(6)], model.encoder, 16
        )
