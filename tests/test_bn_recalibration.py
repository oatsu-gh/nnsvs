"""train.bn_recalibration_batches / dev_seed / dev_epoch_interval / checkpoint_step_interval."""

import logging
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from nnsvs.bin import train_acoustic as train_acoustic_mod
from nnsvs.optimizers import RAdamScheduleFree
from nnsvs.train_util import (
    fixed_rng,
    recalibrate_batch_norm,
    set_epochs_based_on_max_steps_,
)

CPU = torch.device("cpu")
LOGGER = logging.getLogger("test")


class _BN(nn.Module):
    """Linear -> batch norm, with a batch norm layer unused in the forward pass."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 3)
        self.bn = nn.BatchNorm1d(3)
        self.unused = nn.BatchNorm1d(3)
        self.drop = nn.Dropout(0.5)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        return self.drop(self.bn(self.fc(x).transpose(1, 2))).transpose(1, 2)


def _var(bn: nn.BatchNorm1d) -> torch.Tensor:
    assert bn.running_var is not None
    return bn.running_var


def _batches(n: int) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(0)
    xs = [5 + 2 * torch.randn(4, 50, 3, generator=g) for _ in range(n)]
    return [(x, x, torch.full((4,), 50)) for x in xs]


def _bn_input_stats(model: _BN, batches: list) -> tuple[torch.Tensor, torch.Tensor]:
    """Averages of the per-batch mean / variance at the input of ``model.bn``."""
    with torch.no_grad():
        h = [model.fc(x).flatten(0, 1) for x, _, _ in batches]
    return (
        torch.stack([v.mean(0) for v in h]).mean(0),
        torch.stack([v.var(0) for v in h]).mean(0),
    )


def test_recalibrate_batch_norm() -> None:
    model = _BN()
    nn.init.constant_(_var(model.bn), 1e4)
    nn.init.constant_(_var(model.unused), 7.0)
    params = [p.detach().clone() for p in model.parameters()]
    batches = _batches(4)
    rng_state = torch.get_rng_state()
    assert recalibrate_batch_norm(model, batches, CPU) == 1
    assert torch.equal(torch.get_rng_state(), rng_state)
    mean, var = _bn_input_stats(model, batches)
    torch.testing.assert_close(model.bn.running_mean, mean)
    torch.testing.assert_close(_var(model.bn), var)
    assert model.bn.momentum == model.unused.momentum == 0.1
    # kept as they were: weights and the layers not used in the forward pass
    assert torch.equal(_var(model.unused), torch.full((3,), 7.0))
    assert all(
        torch.equal(p, q) for p, q in zip(model.parameters(), params, strict=True)
    )
    assert not any(m.training for m in model.modules())


def test_recalibrate_without_batch_norm() -> None:
    model = nn.Linear(3, 3)
    assert recalibrate_batch_norm(model, _batches(1), CPU) == 0
    assert recalibrate_batch_norm(_BN(), [], CPU) == 0


def test_fixed_rng() -> None:
    torch.manual_seed(1)
    expected = torch.rand(2)
    torch.manual_seed(1)
    with fixed_rng(5, CPU):
        a = torch.rand(2)
    assert torch.equal(torch.rand(2), expected)
    with fixed_rng(5, CPU):
        assert torch.equal(torch.rand(2), a)


def _train(
    out_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    schedule_free: bool = True,
    resume: Path | None = None,
    nepochs: int = 3,
    **train_config: object,
) -> SimpleNamespace:
    """Run train_loop on a toy regression with batch norm, recording the dev phase."""
    torch.manual_seed(0)
    model = _BN()
    if schedule_free:
        optimizer: Any = RAdamScheduleFree(model.parameters(), lr=0.1)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    rec = SimpleNamespace(
        model=model, dev_bn=[], dev_noise=[], dev_expected=[], dev_grad=[]
    )
    train_batches, dev_batches = _batches(3), _batches(2)

    def train_step(
        model: _BN, train: bool, in_feats: torch.Tensor, **_: object
    ) -> tuple:
        model.train() if train else model.eval()
        noise = torch.randn(1)
        if not train:
            rec.dev_noise.append(noise.item())
            rec.dev_grad.append(torch.is_grad_enabled())
            rec.dev_bn.append(_var(model.bn).clone())
            rec.dev_expected.append(_bn_input_stats(model, train_batches[:2])[1])
        loss = ((model(in_feats, torch.tensor([50] * 4), in_feats) - 1) ** 2).mean()
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return loss.detach(), {}

    monkeypatch.setattr(train_acoustic_mod, "train_step", train_step)
    monkeypatch.setattr(train_acoustic_mod, "eval_model", lambda *a, **k: None)
    config = {
        "out_dir": str(out_dir),
        "nepochs": nepochs,
        "checkpoint_epoch_interval": 1,
        "stream_wise_loss": False,
        "feats_criterion": "mse",
        "pitch_reg_weight": 0.0,
        "max_num_eval_utts": 1,
        "optim": {},
        **train_config,
    }
    if resume is not None:
        config["resume"] = {
            "checkpoint": str(resume),
            "load_optimizer": True,
            "continue_training": True,
        }
        checkpoint = torch.load(resume)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    # duck-typed stand-ins for the data loaders and the scalers
    stand_ins: dict[str, Any] = {
        "model": model,
        "data_loaders": {"train_no_dev": train_batches, "dev": dev_batches},
        "in_scaler": SimpleNamespace(min_=[0.0] * 3, scale_=[1.0] * 3),
        "out_scaler": None,
    }
    train_acoustic_mod.train_loop(
        config=OmegaConf.create(
            {
                "train": config,
                "model": {"stream_weights": None},
                "data": {"in_lf0_idx": 0, "in_rest_idx": 1, "use_world_codec": False},
            }
        ),
        logger=LOGGER,
        device=CPU,
        optimizer=optimizer,
        lr_scheduler=torch.optim.lr_scheduler.LambdaLR(
            torch.optim.SGD(model.parameters()), lambda _: 1.0
        ),
        grad_scaler=None,
        samplers={"train_no_dev": None, "dev": None},
        writer=None,
        use_mlflow=False,
        **stand_ins,
    )
    return rec


@pytest.mark.parametrize("schedule_free", [True, False])
def test_train_loop_recalibrates_before_dev_and_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule_free: bool
) -> None:
    rec = _train(tmp_path, monkeypatch, schedule_free, bn_recalibration_batches=2)
    # the dev phase sees the statistics of the weights it evaluates ...
    for actual, expected in zip(rec.dev_bn, rec.dev_expected, strict=True):
        torch.testing.assert_close(actual, expected)
    # ... and so do the checkpoints (weights and statistics of the same epoch)
    for name in ["epoch0001", "epoch0002", "epoch0003", "best_loss", "latest"]:
        model = _BN()
        model.load_state_dict(torch.load(tmp_path / f"{name}.pth")["state_dict"])
        expected = _bn_input_stats(model, _batches(3)[:2])[1]
        torch.testing.assert_close(_var(model.bn), expected)


def test_weights_are_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The option changes only the statistics; without it, they do not match."""
    a = _train(tmp_path / "a", monkeypatch, dev_seed=0)
    b = _train(tmp_path / "b", monkeypatch, dev_seed=0, bn_recalibration_batches=2)
    assert torch.equal(a.model.fc.weight, b.model.fc.weight)
    assert torch.equal(a.model.bn.weight, b.model.bn.weight)
    assert not torch.allclose(a.dev_bn[-1], a.dev_expected[-1])


def test_dev_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Different draws per batch, the same in every epoch (default: always new)."""
    noise = _train(tmp_path, monkeypatch, dev_seed=0).dev_noise
    assert noise == noise[:2] * 3
    assert len(set(noise)) == 2
    assert len(set(_train(tmp_path, monkeypatch).dev_noise)) == 6


def test_dev_phase_without_grad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No graph in the dev phase, and the training after it still works."""
    assert _train(tmp_path, monkeypatch).dev_grad == [False] * 6


@pytest.mark.parametrize(
    ("dev", "evaluation", "checkpoint", "nepochs", "expected"),
    [
        (1, 1, 100, 4, [1, 2, 3, 4]),
        (2, 1, 100, 7, [1, 2, 4, 6, 7]),
        # also where the weights are saved or evaluated
        (4, 1, 3, 9, [1, 3, 4, 6, 8, 9]),
        (4, 5, 100, 11, [1, 4, 5, 8, 10, 11]),
    ],
)
def test_is_dev_epoch(
    dev: int, evaluation: int, checkpoint: int, nepochs: int, expected: list[int]
) -> None:
    epochs = [
        e
        for e in range(1, nepochs + 1)
        if train_acoustic_mod.is_dev_epoch(e, dev, evaluation, checkpoint, nepochs)
    ]
    assert epochs == expected


@pytest.fixture
def _float64() -> Generator[None]:
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


@pytest.mark.usefixtures("_float64")
@pytest.mark.parametrize("schedule_free", [True, False])
def test_dev_epoch_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule_free: bool
) -> None:
    """Fewer dev phases, but the same weights and batch norm statistics are saved.

    float64: this toy model amplifies the rounding of the switch between the training and
    the averaged weights.
    """
    options: dict[str, Any] = {
        "nepochs": 8,
        "checkpoint_epoch_interval": 3,
        "bn_recalibration_batches": 2,
        "dev_seed": 0,
    }
    every, second = (
        _train(
            tmp_path / str(n),
            monkeypatch,
            schedule_free,
            dev_epoch_interval=n,
            **options,
        )
        for n in (1, 2)
    )
    assert len(every.dev_noise) == 2 * 8
    assert len(second.dev_noise) == 2 * 6  # epochs 1, 2, 3, 4, 6, 8
    for name in ("epoch0003", "epoch0006", "latest"):
        a, b = (
            torch.load(tmp_path / str(n) / f"{name}.pth")["state_dict"] for n in (1, 2)
        )
        for k, v in a.items():
            torch.testing.assert_close(b[k], v)


def test_dev_epoch_interval_default() -> None:
    path = Path(train_acoustic_mod.__file__).parent / "conf/train_acoustic/train"
    config = OmegaConf.load(path / "defaults.yaml")
    assert config.dev_epoch_interval == 2


def test_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    options: dict[str, Any] = {"bn_recalibration_batches": 2, "dev_seed": 0}
    _train(tmp_path / "full", monkeypatch, nepochs=4, **options)
    _train(
        tmp_path / "resumed",
        monkeypatch,
        nepochs=4,
        resume=tmp_path / "full" / "epoch0002.pth",
        **options,
    )
    full, resumed = (
        torch.load(tmp_path / d / "latest.pth")["state_dict"]
        for d in ("full", "resumed")
    )
    for k, v in full.items():
        torch.testing.assert_close(resumed[k], v)


def test_checkpoint_step_interval() -> None:
    def interval(steps_per_epoch: int, **kwargs: int) -> int:
        config = OmegaConf.create(
            {"max_train_steps": 40000, "nepochs": -1, "checkpoint_epoch_interval": 100}
            | kwargs
        )
        set_epochs_based_on_max_steps_(config, steps_per_epoch, LOGGER)
        return config.checkpoint_epoch_interval

    assert interval(163) == 100
    assert interval(163, checkpoint_step_interval=4000) == 25
    assert interval(9000, checkpoint_step_interval=4000) == 1
