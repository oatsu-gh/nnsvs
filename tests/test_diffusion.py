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


def _small_diffusion(
    delta_loss_dims: list[int] | None = None, delta_loss_weight: float = 0.0
) -> GaussianDiffusion:
    denoiser = DiffNet(
        in_dim=6,
        encoder_hidden_dim=8,
        residual_layers=2,
        residual_channels=4,
        dilation_cycle_length=2,
    )
    return GaussianDiffusion(
        in_dim=8,
        out_dim=6,
        denoise_fn=denoiser,
        K_step=10,
        delta_loss_dims=delta_loss_dims,
        delta_loss_weight=delta_loss_weight,
    )


def test_diffusion_delta_loss_disabled_by_default() -> None:
    model = _small_diffusion()
    init_seed(0)
    model(torch.rand(2, 20, 8), torch.tensor([20, 15]), torch.rand(2, 20, 6))
    assert model.aux_loss is None


def test_diffusion_delta_loss() -> None:
    model = _small_diffusion(delta_loss_dims=[0, 1], delta_loss_weight=0.5)
    B, T = 2, 20
    lengths = torch.tensor([T, 12])
    noise = torch.randn(B, 1, 6, T)
    t = torch.tensor([0, 9])
    # error only in the padded part of the second item and in a dim outside
    pred = noise.clone()
    pred[1, 0, 0, 13:] += 1.0
    pred[:, 0, 3] += 1.0
    assert model._delta_loss(noise, pred, t, lengths) == 0
    # a step of size 1 at frame 5 of dim 0 of the first item (t = 0)
    pred = noise.clone()
    pred[0, 0, 0, 5:] += 1.0
    w = model.sqrt_recipm1_alphas_cumprod[0].clamp(max=1.0)
    n_valid = 2 * ((T - 1) + (12 - 1))
    expected = w * model.norm_scale / n_valid
    assert torch.allclose(model._delta_loss(noise, pred, t, lengths), expected)

    # training forward sets the weighted loss; it reaches the gradients
    x, y = torch.rand(B, T, 8), torch.rand(B, T, 6)
    init_seed(0)
    model(x, lengths, y)
    assert model.aux_loss is not None and model.aux_loss.requires_grad


def test_train_step_adds_aux_loss() -> None:
    from nnsvs.bin.train_acoustic import pop_aux_losses

    model = nn.ModuleList(
        [_small_diffusion(delta_loss_dims=[0], delta_loss_weight=1.0) for _ in range(2)]
    )
    assert pop_aux_losses(model) is None
    model[0].aux_loss = torch.tensor(1.5)
    model[1].aux_loss = torch.tensor(2.0)
    assert pop_aux_losses(model) == 3.5
    assert all(m.aux_loss is None for m in model)


def test_train_step_total_loss_includes_aux() -> None:
    import logging

    from omegaconf import OmegaConf

    from nnsvs.bin import train_acoustic
    from nnsvs.util import PyTorchStandardScaler

    class _WithAux(FFN):
        def forward(
            self,
            x: torch.Tensor,
            lengths: Lengths | None = None,
            y: torch.Tensor | None = None,
        ) -> torch.Tensor:
            self.aux_loss = torch.tensor(10.0)
            return super().forward(x, lengths, y)

    model = _WithAux(2, 4, 5)
    args = (
        logging.getLogger("test_aux"),
        model,
        OmegaConf.create({"stream_sizes": [5]}),
        OmegaConf.create({"clip_norm": 1.0}),
        torch.optim.SGD(model.parameters(), lr=0.0),
        None,
        True,
        torch.randn(1, 5, 2),
        torch.randn(1, 5, 5),
        torch.tensor([5]),
        PyTorchStandardScaler(torch.zeros(5), torch.ones(5)),
    )
    loss, metrics = train_acoustic.train_step(*args)
    assert metrics["Loss_Aux"] == 10.0
    assert torch.isclose(loss, torch.tensor(metrics["Loss_Feats"]) + 10.0)
    assert model.aux_loss is None
