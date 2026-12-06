import logging
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from nnsvs.bin import train as train_mod
from nnsvs.train_util import EarlyStopping


def _stop_epoch(es: EarlyStopping, losses: list[float]) -> int | None:
    for epoch, loss in enumerate(losses, 1):
        if es.step(loss, epoch):
            return epoch
    return None


def test_patience() -> None:
    losses = [5, 4, 3, 3.5, 3.2, 3.1, 2.9, 3.0, 3.0, 3.0, 3.0]
    es = EarlyStopping(patience=4)
    assert _stop_epoch(es, losses) == 11
    assert es.best_epoch == 7
    assert es.best_loss == 2.9


@pytest.mark.parametrize("patience", [None, 0])
def test_disabled(patience: int | None) -> None:
    es = EarlyStopping(patience=patience)
    assert not es.enabled
    assert _stop_epoch(es, [1.0] + [2.0] * 100) is None
    assert es.best_epoch == 1


def test_min_delta() -> None:
    # improvements of 0.05 do not count with min_delta=0.1
    losses = [1.0, 0.95, 0.9, 0.85, 0.8]
    assert _stop_epoch(EarlyStopping(patience=2, min_delta=0.1), losses) == 3
    assert _stop_epoch(EarlyStopping(patience=2, min_delta=0.0), losses) is None


def _run_train_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dev_losses: list[float],
    early_stopping: dict | None,
) -> tuple[int, float]:
    """Run train_loop with a fake train_step; the model weight is set to the epoch."""
    model = nn.Linear(1, 1, bias=False)
    state = {"epoch": 0, "dev_calls": 0}

    def fake_train_step(model: nn.Linear, train: bool, **kwargs: object) -> tuple:
        if train:
            state["epoch"] += 1
            with torch.no_grad():
                model.weight.fill_(state["epoch"])
            return torch.tensor(0.0), {}
        loss = dev_losses[state["dev_calls"]]
        state["dev_calls"] += 1
        return torch.tensor(loss), {}

    monkeypatch.setattr(train_mod, "train_step", fake_train_step)
    train_config: dict = {
        "out_dir": str(tmp_path),
        "nepochs": len(dev_losses),
        "checkpoint_epoch_interval": 1000,
        "stream_wise_loss": False,
        "feats_criterion": "mse",
    }
    if early_stopping is not None:
        train_config["early_stopping"] = early_stopping
    config = OmegaConf.create(
        {"train": train_config, "model": {"stream_weights": None, "stream_sizes": None}}
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batch = (torch.zeros(1, 1, 1), torch.zeros(1, 1, 1), torch.tensor([1]))
    train_mod.train_loop(
        config=config,
        logger=logging.getLogger("test"),
        device=torch.device("cpu"),
        model=model,  # ty: ignore[invalid-argument-type]
        optimizer=optimizer,
        lr_scheduler=torch.optim.lr_scheduler.StepLR(optimizer, step_size=100),
        grad_scaler=None,
        data_loaders={"train_no_dev": [batch], "dev": [batch]},  # ty: ignore[invalid-argument-type]
        samplers={"train_no_dev": None, "dev": None},
        writer=None,
        out_scaler=None,  # ty: ignore[invalid-argument-type]
        use_mlflow=False,
    )
    latest = torch.load(tmp_path / "latest.pth")["state_dict"]["weight"].item()
    return state["epoch"], latest


def test_train_loop_restore_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev_losses = [3.0, 2.0, 1.0, 1.5, 1.2, 1.1, 1.3, 0.5, 0.6]
    es = {"patience": 3, "min_delta": 0.0, "restore_best": True}
    num_epochs, latest = _run_train_loop(tmp_path, monkeypatch, dev_losses, es)
    assert num_epochs == 6  # best at 3, stopped after 3 bad epochs
    assert latest == 3.0
    assert (tmp_path / "epoch0006.pth").exists()


def test_train_loop_no_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dev_losses = [3.0, 2.0, 1.0, 1.5, 1.2, 1.1, 1.3]
    es = {"patience": 3, "restore_best": False}
    num_epochs, latest = _run_train_loop(tmp_path, monkeypatch, dev_losses, es)
    assert (num_epochs, latest) == (6, 6.0)


def test_train_loop_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dev_losses = [3.0, 2.0, 1.0, 1.5, 1.2, 1.1, 1.3]
    num_epochs, latest = _run_train_loop(tmp_path, monkeypatch, dev_losses, None)
    assert (num_epochs, latest) == (7, 7.0)
