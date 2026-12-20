import pytest
import torch

from nnsvs.parallel_seq import (
    SEQ_TYPES,
    FFConvSeq,
    SeqResF0NonAttentiveDecoder,
    min_gru_scan,
)

IN_DIM, PH_START, PH_END, LF0_IDX = 20, 2, 10, 15


def _inputs(lengths: list[int]) -> torch.Tensor:
    torch.manual_seed(0)
    x = torch.rand(len(lengths), max(lengths), IN_DIM)
    ph = torch.randint(0, PH_END - PH_START, (len(lengths), max(lengths)))
    x[:, :, PH_START:PH_END] = torch.nn.functional.one_hot(ph, PH_END - PH_START)
    return x


def _min_gru_loop(k: torch.Tensor) -> torch.Tensor:
    k_z, k_h = k.chunk(2, dim=-1)
    z = torch.sigmoid(k_z)
    g = torch.where(k_h >= 0, k_h + 0.5, torch.sigmoid(k_h))
    h = torch.zeros_like(k_z[:, 0])
    outs = []
    for t in range(k.size(1)):
        h = (1 - z[:, t]) * h + z[:, t] * g[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1)


def test_min_gru_scan_matches_loop() -> None:
    torch.manual_seed(0)
    k = torch.randn(2, 300, 8) * 3
    out = min_gru_scan(k, torch.ones(2, 300, 1))
    assert torch.allclose(out, _min_gru_loop(k), rtol=1e-4, atol=1e-5)


def _encoder(seq_type: str) -> FFConvSeq:
    return FFConvSeq(
        IN_DIM,
        ff_hidden_dim=16,
        conv_hidden_dim=12,
        out_dim=3,
        seq_type=seq_type,
        seq_dim=8,
        kernel_size=5,
        in_ph_start_idx=PH_START,
        in_ph_end_idx=PH_END,
        embed_dim=6,
    ).eval()


@pytest.mark.parametrize("seq_type", SEQ_TYPES)
def test_ffconvseq_padding_invariant(seq_type: str) -> None:
    model = _encoder(seq_type)
    lengths = [23, 9, 16]
    x = _inputs(lengths)
    with torch.no_grad():
        out = model(x, torch.tensor(lengths))
        assert out.shape == (3, 23, 3)
        for i, n in enumerate(lengths):
            ref = model(x[i : i + 1, :n], [n])
            assert torch.allclose(out[i : i + 1, :n], ref, atol=1e-5)


@pytest.mark.parametrize("seq_type", SEQ_TYPES)
def test_ffconvseq_backward(seq_type: str) -> None:
    model = _encoder(seq_type).train()
    lengths = [23, 9]
    x = _inputs(lengths)
    model(x, lengths).sum().backward()
    for name, p in model.named_parameters():
        if name.startswith("emb."):
            continue  # only the sampled phonemes get gradients
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("seq_type", SEQ_TYPES)
def test_seq_res_f0_decoder(seq_type: str) -> None:
    model = SeqResF0NonAttentiveDecoder(
        seq_type=seq_type,
        seq_dim=8,
        kernel_size=5,
        in_dim=IN_DIM,
        ff_hidden_dim=16,
        conv_hidden_dim=12,
        out_dim=1,
        decoder_layers=1,
        decoder_hidden_dim=8,
        prenet_layers=0,
        zoneout=0.0,
        reduction_factor=4,
        downsample_by_conv=True,
        in_lf0_idx=LF0_IDX,
        in_lf0_min=5.0,
        in_lf0_max=6.5,
        out_lf0_idx=0,
        out_lf0_mean=5.9,
        out_lf0_scale=0.3,
        in_ph_start_idx=PH_START,
        in_ph_end_idx=PH_END,
        embed_dim=6,
    )
    assert not hasattr(model, "lstm")
    lengths = [24, 12]
    x = _inputs(lengths)
    y = torch.randn(2, 24, 1)
    out, lf0_residual = model(x, torch.tensor(lengths), y)
    assert out.shape == (2, 24, 1) and lf0_residual.shape == (2, 24, 1)
    (out.sum() + lf0_residual.sum()).backward()
    assert all(
        p.grad is not None for n, p in model.named_parameters() if "emb" not in n
    )
    model.eval()
    with torch.no_grad():
        pred = model.inference(x[:1], [24])
    assert pred.shape[:2] == (1, 24)
