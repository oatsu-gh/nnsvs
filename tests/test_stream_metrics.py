"""train.stream_metrics of the acoustic training."""

import logging
from pathlib import Path
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from nnsvs.base import PredictionType
from nnsvs.bin import train_acoustic as train_acoustic_mod
from nnsvs.train_util import BestStreams

LOGGER = logging.getLogger("test")
SIZES = {"mgc": 3, "lf0": 1, "vuv": 1, "bap": 2}


class _Hybrid(nn.Module):
    """Four independent streams; bap returns (noise, prediction) like a diffusion."""

    def __init__(self) -> None:
        super().__init__()
        for name, size in SIZES.items():
            self.add_module(f"{name}_model", nn.Linear(4, size))

    def prediction_type(self) -> PredictionType:
        return PredictionType.MULTISTREAM_HYBRID

    def has_residual_lf0_prediction(self) -> bool:
        return False

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, y: torch.Tensor) -> list:
        del lengths
        outs: list = [self.get_submodule(f"{name}_model")(x) for name in SIZES]
        outs[-1] = (y[..., -2:], outs[-1])
        return outs


def _step(model: Any, **kwargs: object) -> tuple[torch.Tensor, dict[str, Any]]:  # noqa: ANN401  # duck-typed
    torch.manual_seed(1)
    options: dict[str, Any] = {
        "optim_config": OmegaConf.create({"clip_norm": 1e9}),
        "optimizer": torch.optim.SGD(model.parameters(), lr=0.1),
        "out_scaler": None,
        **kwargs,
    }
    return train_acoustic_mod.train_step(
        logger=LOGGER,
        model=model,
        model_config=OmegaConf.create({"stream_sizes": list(SIZES.values())}),
        grad_scaler=None,
        train=True,
        in_feats=torch.randn(2, 9, 4),
        out_feats=torch.randn(2, 9, sum(SIZES.values())),
        lengths=torch.tensor([9, 6]),
        feats_criterion="l1",
        pitch_reg_weight=0.0,
        **options,
    )


@pytest.mark.parametrize("stream_wise_loss", [False, True])
def test_stream_losses_sum_to_the_total(stream_wise_loss: bool) -> None:
    torch.manual_seed(0)
    a, b = _Hybrid(), _Hybrid()
    b.load_state_dict(a.state_dict())
    loss, metrics = _step(a, stream_wise_loss=stream_wise_loss, stream_metrics=True)
    expected, default = _step(b, stream_wise_loss=stream_wise_loss)
    # the option only adds the metrics
    assert torch.equal(loss, expected)
    assert all(map(torch.equal, a.parameters(), b.parameters(), strict=True))
    names = {f"Loss_Stream_{name}": size for name, size in SIZES.items()}
    assert metrics.keys() - default.keys() == names.keys()
    total = sum(float(metrics[k]) * n for k, n in names.items()) / sum(names.values())
    assert total == pytest.approx(loss.item(), rel=1e-5)


def test_best_streams(tmp_path: Path) -> None:
    model = _Hybrid()
    best = BestStreams(tmp_path)

    def step(best: BestStreams, epoch: int, **losses: float) -> None:
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(epoch)
        metrics = {f"Loss_Stream_{k}": v for k, v in losses.items()}
        best.step(LOGGER, model, {"Loss": 0.0, **metrics}, epoch)

    def saved(name: str) -> dict[str, Any]:
        return torch.load(tmp_path / f"best_{name}.pth")

    step(best, 1, mgc=3.0, vuv=1.0)
    step(best, 2, mgc=2.0, vuv=1.5)
    assert {p.name for p in tmp_path.iterdir()} == {"best_mgc.pth", "best_vuv.pth"}
    assert (saved("mgc")["epoch"], saved("vuv")["epoch"]) == (2, 1)
    state = saved("vuv")["state_dict"]
    assert state.keys() == {"vuv_model.weight", "vuv_model.bias"}
    assert (state["vuv_model.weight"] == 1).all()

    # a resumed training keeps the best so far, a new one starts over
    step(BestStreams(tmp_path, resume=True), 3, mgc=2.5, vuv=0.5)
    assert (saved("mgc")["epoch"], saved("vuv")["epoch"]) == (2, 3)
    step(BestStreams(tmp_path), 4, mgc=2.5)
    assert saved("mgc")["epoch"] == 4
    # no file for a NaN loss or a stream without its sub-model
    step(BestStreams(tmp_path), 5, mgc=float("nan"), mel=1.0)
    assert saved("mgc")["epoch"] == 4
    assert not (tmp_path / "best_mel.pth").exists()
