from typing import Any

import pytest
import torch
from torch import nn

from nnsvs.acoustic_models import NPSSMDNMultistreamParametricModel
from nnsvs.base import Lengths, PredictionType
from nnsvs.diffsinger import DiffusionResF0
from nnsvs.diffsinger.denoiser import DiffNet
from nnsvs.diffsinger.diffusion import GaussianDiffusion
from nnsvs.diffsinger.fs2 import FFTBlocks, FFTBlocksEncoder
from nnsvs.model import FFN, LSTMEncoder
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


def _diffusion_res_f0(in_dim: int, residual: bool) -> DiffusionResF0:
    diffusion = GaussianDiffusion(
        in_dim=in_dim,
        out_dim=1,
        denoise_fn=DiffNet(
            in_dim=1,
            encoder_hidden_dim=8,
            residual_layers=2,
            residual_channels=4,
            dilation_cycle_length=2,
        ),
        encoder=LSTMEncoder(
            in_dim=in_dim, hidden_dim=2, out_dim=8, num_layers=1, init_type="none"
        ),
        K_step=10,
        norm_scale=1,
    )
    return DiffusionResF0(diffusion, residual=residual, in_lf0_idx=0)


@pytest.mark.parametrize("residual", [True, False])
def test_diffusion_res_f0(residual: bool) -> None:
    model = _diffusion_res_f0(16, residual)
    assert model.prediction_type() == PredictionType.DIFFUSION
    B, T = 2, 30
    init_seed(B * T)
    x = torch.rand(B, T, 16)
    lengths = torch.Tensor([T] * B).long()
    # score F0 +- 300 cent (within the residual bound)
    lf0 = model._score_lf0(x) + 0.5 * model.max_lf0_ratio * (
        2 * torch.rand(B, T, 1) - 1
    )
    y = (lf0 - model.out_lf0_mean) / model.out_lf0_scale
    assert torch.allclose(model._from_unit(x, model._to_unit(x, y)), y, atol=1e-5)

    (noise, x_recon), lf0_residual = model(x, lengths, y)
    assert noise.shape == x_recon.shape == (B, T, 1)
    assert lf0_residual is None
    y_hat = model.inference(x, lengths)
    assert y_hat.shape == (B, T, 1)
    if residual:
        # bounded by residual_f0_max_cent
        res = y_hat * model.out_lf0_scale + model.out_lf0_mean - model._score_lf0(x)
        assert res.abs().max() <= model.max_lf0_ratio + 1e-5


def test_npss_with_diffusion_res_f0() -> None:
    model = NPSSMDNMultistreamParametricModel(
        in_dim=16,
        out_dim=67,
        stream_sizes=[60, 1, 1, 5],
        reduction_factor=1,
        lf0_model=_diffusion_res_f0(16, True),
        mgc_model=FFN(in_dim=17, hidden_dim=5, out_dim=60),
        bap_model=FFN(in_dim=17, hidden_dim=5, out_dim=5),
        vuv_model=FFN(in_dim=17, hidden_dim=5, out_dim=1),
        in_lf0_idx=0,
        vuv_model_bap_conditioning=False,
    )
    B, T = 2, 30
    x = torch.rand(B, T, 16)
    y = torch.rand(B, T, 67)
    lengths = torch.Tensor([T] * B).long()
    (_, lf0, _, _), lf0_residual = model(x, lengths, y)
    assert isinstance(lf0, tuple) and lf0[0].shape == (B, T, 1)
    assert lf0_residual is None
    out, _ = model.inference(x, lengths)
    assert out.shape == (B, T, 67)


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


class _SumModel(nn.Module):
    """Returns the sum of the input dims beyond the score, and keeps the input."""

    def __init__(self, in_dim: int, out_dim: int, in_score: int = 4) -> None:
        super().__init__()
        self.in_dim, self.out_dim, self.in_score = in_dim, out_dim, in_score
        self.seen = torch.empty(0)

    def prediction_type(self) -> PredictionType:
        return PredictionType.DETERMINISTIC

    def is_autoregressive(self) -> bool:
        return False

    def forward(
        self,
        x: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert x.shape[-1] == self.in_dim
        self.seen = x
        total = x[..., self.in_score :].sum(-1, keepdim=True) + 1
        return total.expand(-1, -1, self.out_dim)

    inference = forward


class _SumLf0(_SumModel):
    def forward(  # ty: ignore[incompatible-method-override]
        self,
        x: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        return _SumModel.forward(self, x, lengths), None

    inference = _SumModel.forward


def _sum_npss(
    bap_first: bool = False, noise: float = 0
) -> NPSSMDNMultistreamParametricModel:
    extra = 2 if bap_first else 0
    return NPSSMDNMultistreamParametricModel(
        in_dim=4,
        out_dim=7,
        stream_sizes=[3, 1, 1, 2],
        reduction_factor=1,
        lf0_model=_SumLf0(4, 1),  # ty: ignore[invalid-argument-type]
        mgc_model=_SumModel(5 + extra, 3),  # ty: ignore[invalid-argument-type]
        bap_model=_SumModel(5, 2),  # ty: ignore[invalid-argument-type]
        vuv_model=_SumModel(7, 1),  # ty: ignore[invalid-argument-type]
        mgc_model_bap_conditioning=bap_first,
        mgc_model_bap_noise=noise,
    )


def test_npss_mgc_model_bap_conditioning() -> None:
    x, lengths = torch.zeros(2, 8, 4), [8, 8]
    # lf0 = 1, bap = 1 + lf0 = 2, mgc = 1 + lf0 + 2 bap = 6
    out = _sum_npss(bap_first=True).inference(x, lengths)
    assert isinstance(out, tuple)
    assert (out[0][..., :3] == 6).all() and (out[0][..., 5:] == 2).all()
    # without the conditioning: mgc = 1 + lf0
    out = _sum_npss().inference(x, lengths)
    assert isinstance(out, tuple)
    assert (out[0][..., :3] == 2).all()


def test_npss_mgc_model_bap_noise() -> None:
    init_seed(0)
    x, y = torch.zeros(4, 200, 4), torch.randn(4, 200, 7)
    model = _sum_npss(bap_first=True, noise=0.5)
    mgc_model = model.mgc_model
    assert isinstance(mgc_model, _SumModel)
    model(x, [200] * 4, y)
    diff = mgc_model.seen[..., 5:] - y[..., 5:]
    assert 0 < diff.std() < 0.5
    # the other inputs, and everything in evaluation, are the ground truth
    assert torch.equal(mgc_model.seen[..., 4:5], y[..., 3:4])
    model.eval()
    model(x, [200] * 4, y)
    assert torch.equal(mgc_model.seen[..., 5:], y[..., 5:])
