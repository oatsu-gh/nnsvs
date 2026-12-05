"""Regression tests for bugs fixed in bin/, gen, svs, train_util and utils."""

import argparse
import importlib.util
import logging
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from sklearn.preprocessing import MinMaxScaler as SKMinMaxScaler
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from nnsvs import gen
from nnsvs.bin import train as train_bin
from nnsvs.bin import train_acoustic
from nnsvs.model import FFN
from nnsvs.svs import SPSVS
from nnsvs.train_util import check_resf0_config
from nnsvs.util import MinMaxScaler, PyTorchStandardScaler

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NNSVS_ROOT = Path(__file__).parent.parent


def _load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "scaler", [SKMinMaxScaler(), MinMaxScaler(np.zeros(1), np.ones(1))]
)
def test_force_clip_accepts_both_min_max_scalers(scaler: object) -> None:
    assert isinstance(scaler, gen._MIN_MAX_SCALERS)


def test_svs_requires_config(tmp_path: Path) -> None:
    with pytest.raises(AssertionError):
        SPSVS(tmp_path)


def test_check_resf0_config_warning_format(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("test_check_resf0_config")
    config = OmegaConf.create(
        {"data": {"in_lf0_idx": 0, "in_rest_idx": 1, "out_lf0_idx": 0}}
    )
    model = SimpleNamespace(in_lf0_idx=1, out_lf0_idx=1)
    in_scaler = MinMaxScaler(np.zeros(2), np.ones(2), np.zeros(2), np.ones(2))
    out_scaler = SimpleNamespace(mean_=np.zeros(2), scale_=np.ones(2))
    with caplog.at_level(logging.WARNING), pytest.raises(ValueError):
        check_resf0_config(logger, model, config, in_scaler, out_scaler)  # ty: ignore[invalid-argument-type]
    messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert "in_lf0_idx in model and data config must be same: 1 != 0" in messages


def test_train_step_unwraps_ddp(tmp_path: Path) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1
    )
    try:
        model = DDP(FFN(2, 4, 2))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        out_scaler = PyTorchStandardScaler(torch.zeros(2), torch.ones(2))
        loss, _ = train_bin.train_step(
            model,
            optimizer,
            None,
            True,
            torch.randn(1, 5, 2),
            torch.randn(1, 5, 2),
            torch.tensor([5]),
            out_scaler,
        )
        assert torch.isfinite(loss)
    finally:
        dist.destroy_process_group()


def test_train_step_dataparallel() -> None:
    model = nn.DataParallel(FFN(2, 4, 2).to(DEVICE))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    out_scaler = PyTorchStandardScaler(
        torch.zeros(2, device=DEVICE), torch.ones(2, device=DEVICE)
    )
    loss, _ = train_bin.train_step(
        model,
        optimizer,
        None,
        True,
        torch.randn(1, 5, 2, device=DEVICE),
        torch.randn(1, 5, 2, device=DEVICE),
        torch.tensor([5]),
        out_scaler,
    )
    assert torch.isfinite(loss)


def test_opencpop_create_label_score_uses_utt_id(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_module(NNSVS_ROOT / "utils" / "opencpop2nnsvs.py")
    labels = module.create_label_score(
        ["a", "sil"], ["C4", "C4"], [0.5, 1.0], [0.5, 1.0], [0, 0], utt_id="utt1"
    )
    assert len(labels) == 2
    assert "utt1: ph=sil" in capsys.readouterr().out


def test_run_api_rejects_unknown_suffix(tmp_path: Path) -> None:
    module = _load_module(NNSVS_ROOT / "neutrino_compat" / "bin" / "NEUTRINO.py")
    args = argparse.Namespace(
        input_file=str(tmp_path / "score.txt"), url="http://localhost/", model_dir="m"
    )
    with pytest.raises(ValueError, match="Not supported file type"):
        module.run_api(args, logging.getLogger("test_run_api"))


def test_train_acoustic_step_dataparallel() -> None:
    model = nn.DataParallel(FFN(2, 4, 5).to(DEVICE))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    model_config = OmegaConf.create({"stream_sizes": [2, 1, 1, 1]})
    optim_config = OmegaConf.create({"clip_norm": 1.0})
    out_scaler = PyTorchStandardScaler(
        torch.zeros(5, device=DEVICE), torch.ones(5, device=DEVICE)
    )
    loss, _ = train_acoustic.train_step(
        logging.getLogger("test_train_acoustic"),
        model,
        model_config,
        optim_config,
        optimizer,
        None,
        True,
        torch.randn(1, 5, 2, device=DEVICE),
        torch.randn(1, 5, 5, device=DEVICE),
        torch.tensor([5]),
        out_scaler,
    )
    assert torch.isfinite(loss)


def test_cached_dataset_is_picklable(tmp_path: Path) -> None:
    # forkserver (default on Python 3.14+) pickles the dataset for each worker
    import pickle

    from nnsvs.train_util import Dataset

    path = str(tmp_path / "x.npy")
    np.save(path, np.ones((3, 2)))
    dataset = Dataset([path], [path], [3], allow_cache=True)
    dataset[0]
    assert len(pickle.loads(pickle.dumps(dataset))[0]) == 2
