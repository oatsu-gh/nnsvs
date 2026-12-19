"""train.cuda_graph (nnsvs.cuda_graph): CPU tests of the default path, CUDA tests of graphs."""

import copy
import logging
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from nnsvs import cuda_graph
from nnsvs.acoustic_models import (
    BiLSTMResF0NonAttentiveDecoder,
    NPSSMDNMultistreamParametricModel,
)
from nnsvs.bin.train_acoustic import compute_loss, train_step
from nnsvs.cuda_graph import (
    ShapeGraphs,
    capture_limit,
    from_config,
    host_available_gb,
    select_by_lengths,
)
from nnsvs.diffsinger.denoiser import DiffNet
from nnsvs.diffsinger.diffusion import GaussianDiffusion
from nnsvs.model import FFConvLSTM
from nnsvs.multistream import split_streams
from nnsvs.util import PyTorchStandardScaler, make_non_pad_mask

logger = logging.getLogger(__name__)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")

IN_DIM, PH = 20, (2, 8)  # in_rest_idx 0, in_lf0_idx 1, one-hot phonemes in [2, 8)
STREAMS = [3, 1, 1, 4]
CONFIG = OmegaConf.create(
    {
        "stream_sizes": STREAMS,
        "has_dynamic_features": [False] * 4,
        "num_windows": 1,
        "stream_weights": None,
    }
)
OPTIM = OmegaConf.create({"clip_norm": 3.0})


def _ffconvlstm(in_dim: int, out_dim: int, dropout: float = 0.0) -> FFConvLSTM:
    return FFConvLSTM(
        in_dim=in_dim,
        ff_hidden_dim=8,
        conv_hidden_dim=8,
        lstm_hidden_dim=4,
        out_dim=out_dim,
        dropout=dropout,
        in_ph_start_idx=PH[0],
        in_ph_end_idx=PH[1],
        embed_dim=8,
    )


def _diffusion(out_dim: int) -> GaussianDiffusion:
    return GaussianDiffusion(
        in_dim=IN_DIM + 1,
        out_dim=out_dim,
        denoise_fn=DiffNet(
            in_dim=out_dim,
            encoder_hidden_dim=8,
            residual_layers=2,
            residual_channels=4,
            dilation_cycle_length=2,
        ),
        encoder=_ffconvlstm(IN_DIM + 1, 8),
        K_step=10,
    )


def _model(vuv_dropout: float = 0.0) -> NPSSMDNMultistreamParametricModel:
    """A tiny etk_acoustic_nnsvs_llsm_psdres_stats_multi_ar_f0_diff."""
    lf0_params: dict[str, Any] = {
        "in_lf0_idx": 1,
        "in_lf0_min": 5.0,
        "in_lf0_max": 7.0,
        "out_lf0_mean": 6.0,
        "out_lf0_scale": 0.3,
    }
    return NPSSMDNMultistreamParametricModel(
        in_dim=IN_DIM,
        out_dim=sum(STREAMS),
        stream_sizes=STREAMS,
        reduction_factor=4,
        lf0_model=BiLSTMResF0NonAttentiveDecoder(
            in_dim=IN_DIM,
            ff_hidden_dim=8,
            conv_hidden_dim=8,
            lstm_hidden_dim=4,
            num_lstm_layers=2,
            out_dim=1,
            decoder_layers=1,
            decoder_hidden_dim=8,
            prenet_layers=0,
            zoneout=0.0,
            reduction_factor=4,
            downsample_by_conv=True,
            out_lf0_idx=0,
            in_ph_start_idx=PH[0],
            in_ph_end_idx=PH[1],
            embed_dim=8,
            **lf0_params,
        ),
        mgc_model=_diffusion(STREAMS[0]),
        bap_model=_diffusion(STREAMS[3]),
        vuv_model=_ffconvlstm(IN_DIM + 1 + STREAMS[0], 1, vuv_dropout),
        in_rest_idx=0,
        out_lf0_idx=STREAMS[0],
        vuv_model_bap_conditioning=False,
        vuv_model_lf0_conditioning=True,
        vuv_model_mgc_conditioning=True,
        **lf0_params,
    )


def _batch(
    lengths: Sequence[int], device: torch.device, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    B, T = len(lengths), max(lengths)
    x = torch.rand(B, T, IN_DIM, generator=g)
    x[:, :, 0] = 0.0  # no rests
    x[:, :, PH[0] : PH[1]] = 0.0
    ph = torch.randint(PH[0], PH[1], (B, T), generator=g)
    x.scatter_(2, ph.unsqueeze(-1), 1.0)
    y = torch.randn(B, T, sum(STREAMS), generator=g)
    lens = torch.tensor(lengths)
    pad = ~make_non_pad_mask(lens).unsqueeze(-1)
    return (
        x.masked_fill(pad, 0).to(device),
        y.masked_fill(pad, 0).to(device),
        lens,
    )


def _scaler(device: torch.device) -> PyTorchStandardScaler:
    n = sum(STREAMS)
    return PyTorchStandardScaler(torch.zeros(n), torch.ones(n)).to(device)


def _step(
    model: NPSSMDNMultistreamParametricModel,
    optimizer: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    train: bool = True,
    grad_scaler: torch.amp.GradScaler | None = None,
    cuda_graphs: ShapeGraphs | None = None,
) -> tuple[torch.Tensor, dict]:
    in_feats, out_feats, lengths = batch
    return train_step(
        logger=logger,
        model=model,
        model_config=CONFIG,
        optim_config=OPTIM,
        optimizer=optimizer,
        grad_scaler=grad_scaler,
        train=train,
        in_feats=in_feats,
        out_feats=out_feats,
        lengths=lengths,
        out_scaler=_scaler(in_feats.device),
        feats_criterion="l1",
        pitch_reg_weight=0.0,
        cuda_graphs=cuda_graphs,
    )


# --- CPU: the default path (train.cuda_graph disabled) ---


def test_select_by_lengths_matches_masked_select() -> None:
    lengths = [7, 5, 2]
    x = torch.randn(3, 7, 4, requires_grad=True)
    mask = make_non_pad_mask(torch.tensor(lengths)).unsqueeze(-1)
    ref = x.masked_select(mask)
    out = select_by_lengths(x, mask, lengths)
    assert torch.equal(out, ref)
    (g_ref,) = torch.autograd.grad((ref * ref.detach()).sum(), x)
    (g_out,) = torch.autograd.grad((out * out.detach()).sum(), x)
    assert torch.equal(g_out, g_ref)
    # (B, T) and a (B, T, 1) mask broadcast to (B, T, D)
    y = torch.randn(3, 7)
    assert torch.equal(select_by_lengths(y, mask.squeeze(-1), lengths), y[mask[..., 0]])


def test_from_config_disabled() -> None:
    model = nn.Linear(1, 1)
    cpu = torch.device("cpu")
    assert from_config(None, model, cpu, logger) is None
    assert from_config({"enabled": False}, model, cpu, logger) is None
    assert from_config({"enabled": True}, model, cpu, logger) is None  # no CUDA


def test_capture_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    assert 0 < host_available_gb() < float("inf")
    monkeypatch.setattr(cuda_graph, "host_available_gb", lambda: 5.0)
    monkeypatch.setattr(cuda_graph, "gpu_available_gb", lambda: 3.0)
    assert capture_limit(3, 4) is None
    assert capture_limit(3, 4, 4.0, 2.0) is None
    assert "max_graphs" in str(capture_limit(4, 4, 4.0, 2.0))
    assert "host RAM" in str(capture_limit(0, 4, 6.0, 2.0))
    assert "GPU memory" in str(capture_limit(0, 4, 4.0, 3.5))
    # limits <= 0 are off (no CUDA query on CPU)
    monkeypatch.setattr(cuda_graph, "gpu_available_gb", None)
    assert capture_limit(0, 4, 0.0, 0.0) is None


def test_train_step_default_path() -> None:
    """train_step without graphs: the original loss (masked L1 over all streams)."""
    torch.manual_seed(0)
    model = _model(vuv_dropout=0.1)
    ref_model = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ref_opt = torch.optim.Adam(ref_model.parameters(), lr=1e-3)
    for i, lengths in enumerate([[16, 12, 9], [16, 16], [16, 12, 9]]):
        batch = _batch(lengths, torch.device("cpu"), seed=i)
        torch.manual_seed(100 + i)
        loss, _ = _step(model, opt, batch)

        torch.manual_seed(100 + i)
        in_feats, out_feats, lens = batch
        ref_model.train()
        ref_opt.zero_grad()
        preds, _ = ref_model(in_feats, lens, out_feats)
        mask = make_non_pad_mask(lens).unsqueeze(-1)
        total, N = torch.zeros(()), 0
        for pred, y in zip(preds, split_streams(out_feats, STREAMS), strict=True):
            a, b = pred if isinstance(pred, tuple) else (pred, y)
            err = (a.masked_select(mask) - b.masked_select(mask)).abs()
            total, N = total + err.sum(), N + err.numel()
        ref_loss = total / N
        ref_loss.backward()
        nn.utils.clip_grad_norm_(ref_model.parameters(), OPTIM.clip_norm)
        ref_opt.step()
        assert torch.equal(loss, ref_loss)
    for p, q in zip(model.parameters(), ref_model.parameters(), strict=True):
        assert torch.equal(p, q)


def test_compute_loss_select_by_lengths() -> None:
    """The capturable masked_select gives the same loss and gradients."""
    model = _model()
    batch = _batch([16, 12, 9], torch.device("cpu"))
    in_feats, out_feats, lengths = batch
    mask = make_non_pad_mask(lengths).unsqueeze(-1)

    def run(select: Callable) -> tuple[torch.Tensor, list[torch.Tensor]]:
        torch.manual_seed(0)
        model.zero_grad()
        loss = compute_loss(
            model,
            CONFIG,
            in_feats,
            out_feats,
            lengths,
            mask,
            feats_criterion="l1",
            masked_select=select,
        )[0]
        loss.backward()
        return loss, [p.grad.clone() for p in model.parameters() if p.grad is not None]

    ref_loss, ref_grads = run(torch.masked_select)
    loss, grads = run(partial(select_by_lengths, lengths=lengths.tolist()))
    assert torch.equal(loss, ref_loss)
    assert len(grads) == len(ref_grads)
    for a, b in zip(grads, ref_grads, strict=True):
        assert torch.equal(a, b)


# --- CUDA: graphs vs eager ---


def _run(
    graphed: bool,
    shapes: list[list[int]],
    amp: bool,
    vuv_dropout: float = 0.0,
    train: bool = True,
    max_graphs: int = 512,
) -> tuple[list[float], NPSSMDNMultistreamParametricModel, ShapeGraphs | None]:
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = _model(vuv_dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda") if amp else None
    graphs = (
        ShapeGraphs(model.parameters(), warmup_steps=1, max_graphs=max_graphs)
        if graphed
        else None
    )
    torch.manual_seed(1)
    losses = []
    for i, lengths in enumerate(shapes):
        batch = _batch(lengths, device, seed=i)
        loss, _ = _step(model, opt, batch, train, scaler, graphs)
        losses.append(loss.item())
    return losses, model, graphs


# 3 shapes (two with the same padded shape and different lengths), each 3 times
SHAPES = [[32, 24, 9], [32, 32, 20], [32, 28, 17]] * 3


@cuda
@pytest.mark.parametrize("amp", [False, True])
def test_graphs_match_eager(amp: bool) -> None:
    torch.backends.cudnn.deterministic = True
    try:
        eager, eager_model, _ = _run(False, SHAPES, amp)
        graph, graph_model, graphs = _run(True, SHAPES, amp)
    finally:
        torch.backends.cudnn.deterministic = False
    assert graphs is not None
    assert len(graphs.graphs) == 3 and not graphs.failed
    torch.testing.assert_close(graph, eager, rtol=1e-4, atol=1e-5)
    for p, q in zip(graph_model.parameters(), eager_model.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=1e-3, atol=1e-5)


@cuda
def test_graphs_limit_eager_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys beyond a limit run eagerly (the same losses); captured graphs are kept."""
    monkeypatch.setattr(cuda_graph, "host_available_gb", lambda: 1.0)
    graphs = ShapeGraphs([], warmup_steps=0, min_free_host_gb=2.0)
    assert not graphs._can_capture("k", backward=False)
    assert "host RAM" in graphs.summary()
    monkeypatch.undo()
    torch.backends.cudnn.deterministic = True
    try:
        eager, _, _ = _run(False, SHAPES, amp=False)
        graph, _, graphs = _run(True, SHAPES, amp=False, max_graphs=2)
    finally:
        torch.backends.cudnn.deterministic = False
    assert graphs is not None and len(graphs.graphs) == 2 and graphs.full is not None
    torch.testing.assert_close(graph, eager, rtol=1e-4, atol=1e-5)


@cuda
def test_graphs_dev_forward_only() -> None:
    eager, _, _ = _run(False, SHAPES, amp=False, train=False)
    graph, _, graphs = _run(True, SHAPES, amp=False, train=False)
    assert graphs is not None and len(graphs.graphs) == 3
    torch.testing.assert_close(graph, eager, rtol=1e-4, atol=1e-5)


@cuda
def test_graphs_rng_varies_across_replays() -> None:
    """Diffusion noise/time steps and dropout differ in each replay of the same batch."""
    losses, _, graphs = _run(True, [[32, 24, 9]] * 5, amp=False, vuv_dropout=0.1)
    assert graphs is not None and len(graphs.graphs) == 1 and not graphs.failed
    assert len(set(losses[1:])) == len(losses[1:])

    # a graph of random ops gives the same numbers as eager mode
    graphs = ShapeGraphs([], warmup_steps=1)
    x = torch.zeros(4, device="cuda")

    def fn(xs: Sequence[torch.Tensor]) -> torch.Tensor:
        return xs[0] + torch.randn(4, device="cuda")

    torch.manual_seed(0)
    out = [graphs("k", [x], fn, backward=False).clone() for _ in range(4)]
    torch.manual_seed(0)
    ref = [fn([x]) for _ in range(4)]
    assert len(graphs.graphs) == 1
    for a, b in zip(out, ref, strict=True):
        torch.testing.assert_close(a, b)


@cuda
def test_graphs_cudnn_lstm_dropout_varies() -> None:
    """The dropout of cuDNN LSTMs (its own RNG state) differs in each replay."""
    torch.manual_seed(0)
    model = _ffconvlstm(IN_DIM, 4, dropout=0.5).cuda().train()
    x, _, lengths = _batch([32, 24, 9], torch.device("cuda"))
    graphs = ShapeGraphs([], warmup_steps=1)

    def fn(xs: Sequence[torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            return model(xs[0], lengths)

    outs = [graphs("k", [x], fn, backward=False).clone() for _ in range(4)]
    assert len(graphs.graphs) == 1 and not graphs.failed
    for i in range(1, 4):
        assert not torch.allclose(outs[i], outs[i - 1])
