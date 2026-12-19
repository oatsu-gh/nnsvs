import logging
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.optim.lr_scheduler import LRScheduler, StepLR
from torch.utils.data import DataLoader, TensorDataset

from nnsvs.train_util import (
    ShuffleBatchSampler,
    get_train_state,
    resume_training_state,
    save_checkpoint,
)

logger = logging.getLogger(__name__)


def _setup() -> tuple[nn.Module, torch.optim.Optimizer, LRScheduler, DataLoader]:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.Adam(model.parameters())
    lr_scheduler = StepLR(optimizer, step_size=1, gamma=0.5)
    # batch_by_size gives numpy integers
    batches = [list(np.array(b)) for b in ([0, 1], [2, 3], [4], [5, 6])]
    loader = DataLoader(
        TensorDataset(torch.arange(7)), batch_sampler=ShuffleBatchSampler(batches)
    )
    return model, optimizer, lr_scheduler, loader


def _resume_config(path: Path, **kwargs: object) -> DictConfig:
    return OmegaConf.create(
        {
            "checkpoint": str(path),
            "load_optimizer": True,
            "continue_training": True,
            **kwargs,
        }
    )


def test_resume_training_state(tmp_path: Path) -> None:
    model, optimizer, lr_scheduler, loader = _setup()
    for _ in range(3):
        list(loader)  # shuffles the batches in place
    lr_scheduler.step()
    lr_scheduler.step()
    state = get_train_state(2, 9, None, loader)
    save_checkpoint(
        logger, tmp_path, model, optimizer, lr_scheduler, 2, train_state=state
    )
    expected = (
        [b[0].tolist() for b in loader],
        random.random(),
        np.random.rand(),
        torch.rand(1).item(),
    )

    # svs.py loads checkpoints with weights_only=True
    torch.load(tmp_path / "epoch0002.pth", weights_only=True)

    _, _, lr_scheduler2, loader2 = _setup()
    epoch, train_iter = resume_training_state(
        logger, _resume_config(tmp_path / "epoch0002.pth"), lr_scheduler2, None, loader2
    )
    assert (epoch, train_iter) == (2, 9)
    assert lr_scheduler2.last_epoch == 2
    assert (
        [b[0].tolist() for b in loader2],
        random.random(),
        np.random.rand(),
        torch.rand(1).item(),
    ) == expected


def test_resume_legacy_checkpoint(tmp_path: Path) -> None:
    model, optimizer, lr_scheduler, _ = _setup()
    save_checkpoint(logger, tmp_path, model, optimizer, lr_scheduler, 3, is_best=True)
    path = tmp_path / "best_loss.pth"

    _, _, lr_scheduler2, loader2 = _setup()
    with pytest.raises(ValueError, match=r"resume\.epoch"):
        resume_training_state(
            logger, _resume_config(path), lr_scheduler2, None, loader2
        )
    config = _resume_config(path, epoch=3, train_iter=13)
    assert resume_training_state(logger, config, lr_scheduler2, None, loader2) == (
        3,
        13,
    )
    # best_loss.pth is saved before the scheduler step of its epoch
    assert lr_scheduler2.last_epoch == 3


def test_resume_disabled() -> None:
    _, _, lr_scheduler, loader = _setup()
    config = OmegaConf.create({"checkpoint": "", "load_optimizer": False})
    assert resume_training_state(logger, config, lr_scheduler, None, loader) == (0, 1)
