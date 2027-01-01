import pytest
import torch

from nnsvs.acoustic_models import TwoStateParametricModel
from nnsvs.base import BaseModel, Lengths
from nnsvs.diffsinger import DiffNet, GaussianDiffusion
from nnsvs.model import FFConvLSTM

IN, MGC, BAP, EDGE = 20, 6, 5, 3


class Constant(BaseModel):
    def __init__(self, *values: float) -> None:
        super().__init__()
        self.values = torch.tensor(values)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.values.expand(*x.shape[:2], -1)


def _encoder(in_dim: int, out_dim: int) -> FFConvLSTM:
    return FFConvLSTM(
        in_dim,
        ff_hidden_dim=16,
        conv_hidden_dim=8,
        lstm_hidden_dim=4,
        num_lstm_layers=1,
        out_dim=out_dim,
    )


def _diffusion(in_dim: int, out_dim: int) -> GaussianDiffusion:
    return GaussianDiffusion(
        in_dim,
        out_dim,
        DiffNet(out_dim, encoder_hidden_dim=8, residual_layers=2, residual_channels=8),
        encoder=_encoder(in_dim, 8),
        K_step=100,
        sigma_data=0.1,
        sample_steps=[99, 20, 2],
    )


def _model(**kwargs: bool) -> TwoStateParametricModel:
    torch.manual_seed(0)
    cond = IN + 1 + EDGE
    return TwoStateParametricModel(
        in_dim=IN,
        out_dim=MGC + 2 + BAP,
        stream_sizes=[MGC, 1, 1, BAP],
        reduction_factor=4,
        lf0_model=_encoder(IN, 1),
        mgc_model=_diffusion(cond + BAP, MGC),
        bap_model=_diffusion(cond, BAP),
        vuv_model=_encoder(IN + 1 + MGC, 1),
        silent_model=_encoder(cond, MGC + BAP),
        edge_model=_encoder(IN, EDGE),
        vuv_model_bap_conditioning=False,
        vuv_model_mgc_conditioning=True,
        **kwargs,
    ).eval()


def _edges(T: int, silent: slice) -> torch.Tensor:
    edges = torch.zeros(1, T, EDGE)
    edges[:, silent, 2] = 1
    return edges


def test_switch() -> None:
    """The silent frames come from silent_model only, the others are not changed by it"""
    model, x = _model(), torch.rand(1, 24, IN)
    outs = []
    for value in (0.0, 100.0):
        with torch.no_grad():
            model.silent_model = Constant(*[value] * (MGC + BAP))
            torch.manual_seed(1)
            outs.append(model(x, [24], edges=_edges(24, slice(8, 12)))[0])
    diff = (outs[1] - outs[0])[0]
    feats = torch.cat([diff[:, :MGC], diff[:, MGC + 2 :]], -1)
    assert torch.equal(feats[8:12], torch.full((4, MGC + BAP), 100.0))
    assert torch.equal(feats[:8], torch.zeros(8, MGC + BAP))
    assert torch.equal(feats[12:], torch.zeros(12, MGC + BAP))
    assert torch.equal(diff[:, MGC], torch.zeros(24))  # lf0


def test_inference() -> None:
    """Padding to the reduction factor, a batch of different lengths, and the edges"""
    model, x = _model(), torch.rand(2, 22, IN)
    lengths = torch.tensor([22, 17])
    with torch.no_grad():
        out, _ = model.inference(x, lengths)
        edges = model.predict_edges(x, lengths)
        model.edge_model = Constant(9, -9, -9)
        silent = model.predict_edges(x, lengths)
    assert out.shape == (2, 22, MGC + 2 + BAP)
    assert torch.isfinite(out).all()
    assert edges.shape == (2, 22, EDGE)
    assert silent[..., 2].sum(1).tolist() == [22, 17]


def test_errors() -> None:
    model, x = _model(), torch.rand(1, 8, IN)
    with pytest.raises(NotImplementedError):
        model(x, [8], torch.rand(1, 8, MGC + 2 + BAP))
    with pytest.raises(ValueError, match="before MGC"):
        _model(mgc_model_bap_conditioning=False)
