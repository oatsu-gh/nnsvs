"""DataLoader objects must survive spawn workers (Windows default)."""

import logging
import pickle
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from nnsvs.train_util import (
    ShuffleBatchSampler,
    collate_fn_default,
    collate_fn_random_segments,
    get_data_loaders,
)

N_FILES = 4


def _make_config(tmp_path: Path, num_workers: int, batch_max_frames: int) -> DictConfig:
    rng = np.random.default_rng(0)
    cfg: dict = {"num_workers": num_workers, "pin_memory": False, "allow_cache": True}
    for phase in ("train_no_dev", "dev"):
        for kind in ("in", "out"):
            d = tmp_path / phase / kind
            d.mkdir(parents=True)
            for i in range(N_FILES):
                np.save(d / f"u{i}-feats.npy", rng.normal(size=(30 + i, 3)))
        cfg[phase] = {
            "in_dir": str(tmp_path / phase / "in"),
            "out_dir": str(tmp_path / phase / "out"),
        }
    cfg.update(
        batch_max_frames=batch_max_frames,
        batch_size=2,
        filter_long_segments=False,
        filter_num_frames=6000,
        filter_min_num_frames=0,
    )
    return OmegaConf.create(cfg)


@pytest.mark.parametrize("batch_max_frames", [-1, 100])
@pytest.mark.parametrize("random_segments", [False, True])
def test_get_data_loaders_spawn(
    tmp_path: Path, batch_max_frames: int, random_segments: bool
) -> None:
    """Datasets, samplers and collate_fn pickle, and spawn workers can iterate."""
    cfg = _make_config(tmp_path, 2, batch_max_frames)
    collate_fn = (
        partial(collate_fn_random_segments, max_time_frames=16)
        if random_segments
        else collate_fn_default
    )
    loaders, _ = get_data_loaders(cfg, collate_fn, logging.getLogger("test"))
    loader = loaders["train_no_dev"]
    assert loader.persistent_workers
    pickle.dumps(loader.dataset)
    pickle.dumps(collate_fn)
    pickle.dumps(ShuffleBatchSampler([[0, 1], [2, 3]]))

    # Rebuild with the spawn context (get_data_loaders uses the platform default)
    extra: dict[str, Any] = (
        {"batch_sampler": loader.batch_sampler}
        if batch_max_frames > 0
        else {"batch_size": 2}
    )
    spawn_loader = DataLoader(
        loader.dataset,
        collate_fn=collate_fn,
        num_workers=2,
        multiprocessing_context="spawn",
        persistent_workers=True,
        **extra,
    )
    for _ in range(2):
        n = sum(1 for _ in spawn_loader)
        assert n == len(spawn_loader)
