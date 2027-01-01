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


class _OracleDenoiser(torch.nn.Module):
    """Returns the output with which the x0 estimate is exactly ``x0``."""

    in_dim = 3

    def __init__(self, x0: float, sigma_data: float) -> None:
        super().__init__()
        self.x0, self.sigma_data = x0, sigma_data
        self.seen: list[int] = []

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        self.seen.append(int(t[0]))
        betas = torch.linspace(1e-4, 0.06, 100)
        abar = torch.cumprod(1 - betas, 0)[t][:, None, None, None]
        sigma = (1 / abar - 1).sqrt()
        var = sigma**2 + self.sigma_data**2
        skip, out = self.sigma_data**2 / var, sigma * self.sigma_data / var.sqrt()
        return (skip * x / abar.sqrt() - self.x0) / out


@pytest.mark.parametrize("steps", [[99], [99, 15, 6, 2], list(range(99, 0, -7))])
def test_few_step_diffusion_recovers_x0(steps: list[int]) -> None:
    net = _OracleDenoiser(0.3, 0.1)
    model = GaussianDiffusion(
        in_dim=4, out_dim=3, denoise_fn=net, sigma_data=0.1, sample_steps=steps
    )
    y_hat = model.inference(torch.zeros(2, 7, 4))
    assert net.seen == steps
    assert torch.allclose(
        y_hat, torch.full((2, 7, 3), 0.3 * model.norm_scale), atol=1e-3
    )
    # the training target is what the oracle returns
    target, pred = model(torch.zeros(2, 7, 4), None, torch.full((2, 7, 3), 3.0))
    assert torch.allclose(target, pred, atol=1e-3)


def test_few_step_diffusion_noise_levels() -> None:
    model = GaussianDiffusion(
        in_dim=4,
        out_dim=3,
        denoise_fn=_OracleDenoiser(0.0, 0.1),
        sigma_data=0.1,
        sample_steps=[99, 15],
    )
    init_seed(0)
    t = model._random_steps(20000, torch.device("cpu"))
    level = model.sqrt_recipm1_alphas_cumprod.log()
    assert t.min() == 1 and t.max() == 99
    # uniform on a log scale: as many samples in the lower half as in the upper half
    low = (level[t] < (level[1] + level[99]) / 2).float().mean()
    assert abs(low - 0.5) < 0.05


@pytest.mark.parametrize(
    "params",
    [
        {"sigma_data": 0.1},
        {"sample_steps": [99, 15]},
        {"sigma_data": 0.0, "sample_steps": [99, 15]},
        {"sigma_data": 0.1, "sample_steps": [15, 99]},
        {"sigma_data": 0.1, "sample_steps": [99, 99]},
        {"sigma_data": 0.1, "sample_steps": [100, 15]},
        {"sigma_data": 0.1, "sample_steps": [15, -1]},
    ],
)
def test_few_step_diffusion_invalid_params(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        GaussianDiffusion(
            in_dim=4, out_dim=3, denoise_fn=_DivergingDenoiser(), **params
        )
