import logging
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch
from torch.utils import data as data_utils

from nnsvs.bin.train_acoustic import drop_diffusion_metrics
from nnsvs.diffsinger.denoiser import DiffNet, compile_diffnet, skip_diffnet
from nnsvs.train_util import (
    ShuffleBatchSampler,
    collate_fn_default,
    eval_llsm_model,
    iter_batches,
    save_checkpoint,
)
from nnsvs.util import PyTorchStandardScaler


def test_diffnet_channels_last() -> None:
    torch.manual_seed(0)
    net = DiffNet(
        in_dim=6, encoder_hidden_dim=8, residual_layers=5, residual_channels=16
    )
    torch.nn.init.normal_(net.output_projection.weight)  # zeros by default
    x, t, cond = torch.randn(2, 1, 6, 40), torch.tensor([3, 50]), torch.randn(2, 8, 40)
    outs, grads = [], []
    for fast_forward in (None, net._forward_channels_last):
        net.fast_forward = fast_forward
        net.zero_grad()
        y = net(x, t, cond)
        y.square().sum().backward()
        outs.append(y.detach())
        grads.append([p.grad for p in net.parameters() if p.grad is not None])
    assert outs[0].shape == x.shape
    torch.testing.assert_close(*outs, rtol=1e-4, atol=1e-5)
    assert len(grads[0]) == len(grads[1]) == len(list(net.parameters()))
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)


def _loader() -> data_utils.DataLoader:
    feats = [np.full((n, 2), n, dtype=np.float32) for n in (3, 7, 5, 4, 9)]
    data: data_utils.Dataset = [(x, x) for x in feats]  # ty: ignore[invalid-assignment]
    sampler = ShuffleBatchSampler([[0, 1, 2], [3, 4]], shuffle=False)
    return data_utils.DataLoader(
        data, batch_sampler=sampler, collate_fn=collate_fn_default
    )


def test_iter_batches() -> None:
    plain, prefetched = (list(iter_batches(_loader(), n)) for n in (0, 2))
    assert [b[2].tolist() for b in plain] == [[7, 5, 3], [9, 4]]
    assert plain[0][0][:, 0, 0].tolist() == [7, 5, 3]
    for a, b in zip(plain, prefetched, strict=True):
        for x, y in zip(a, b, strict=True):
            assert torch.equal(x, y)
    # Stopping halfway does not hang
    assert next(iter(iter_batches(_loader(), 2)))[2].tolist() == [7, 5, 3]


def test_save_checkpoint_in_thread(tmp_path: Path) -> None:
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    weight = model.weight.detach().clone()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    with ThreadPoolExecutor(1) as writer:
        for epoch in (1, 2):
            save_checkpoint(
                logging.getLogger(), tmp_path, model, optimizer, scheduler, epoch,
                train_state={"epoch": epoch}, writer=writer,
            )  # fmt: skip
            with torch.no_grad():
                model.weight.zero_()  # must not reach the file of the first epoch
    first, last = (
        torch.load(tmp_path / f"{n}.pth", weights_only=False)
        for n in ("epoch0001", "latest")
    )
    assert torch.equal(first["state_dict"]["weight"], weight)
    assert first["epoch"] == 1 and last["epoch"] == 2
    assert first["optimizer_state"]["state"][0]["exp_avg"].shape == weight.shape


def test_skip_diffnet() -> None:
    net = DiffNet(in_dim=6, encoder_hidden_dim=8, residual_layers=1)
    torch.nn.init.normal_(net.output_projection.weight)
    args = torch.randn(1, 1, 6, 9), torch.tensor([3]), torch.randn(1, 8, 9)
    with skip_diffnet(net):
        assert not net(*args).any()
    assert net(*args).any()


def test_drop_diffusion_metrics() -> None:
    x = torch.zeros(1)
    names = [f"ObjEval_{k}" for k in ("MGC_MCD", "F0_RMSE", "VUV_ERR", "BAP_MCD")]
    dist = dict.fromkeys(names, 1.0)
    drop_diffusion_metrics(dist, [(x, x), x, x, (x, x)])
    assert list(dist) == ["ObjEval_F0_RMSE", "ObjEval_VUV_ERR"]


class _Echo(torch.nn.Module):
    """The input features are the prediction."""

    def inference(self, x: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        assert x.shape[:2] == (1, lengths[0])
        return x


class _Writer(NamedTuple):
    logs: dict[str, np.ndarray]

    def add(self, tag: str, value: np.ndarray, *_: object) -> None:
        assert tag not in self.logs
        self.logs[tag] = np.asarray(value)

    add_audio = add_scalar = add


def test_eval_llsm_in_process() -> None:
    llsm = pytest.importorskip("nnsvs.llsm")
    pytest.importorskip("pyllsm2")
    t = np.arange(24000) / 48000
    wav = sum(np.sin(2 * np.pi * 200 * k * t) / k for k in range(1, 20)) * 0.1
    wav = wav + 0.001 * np.random.default_rng(0).standard_normal(len(t))
    f0 = np.full(100, 200.0)
    feats = torch.from_numpy(
        llsm.encode_features(llsm.analyze(wav, f0, 48000), 48000)
    ).float()
    dim = feats.shape[1]
    scaler = PyTorchStandardScaler(torch.zeros(dim), torch.ones(dim))
    model: Any = _Echo()
    logs = []
    with ProcessPoolExecutor(1) as executor:
        for e in (None, executor):
            writer: Any = _Writer({})
            eval_llsm_model(
                "dev", 1, model, feats[None], feats[None], torch.tensor([len(feats)]),
                scaler, writer, 48000, executor=e,
            )  # fmt: skip
            logs.append(writer.logs)
    assert {"dev_utt0_reference", "dev_utt0_inference"} < set(logs[0])
    assert logs[0].keys() == logs[1].keys()
    for k, v in logs[0].items():
        np.testing.assert_allclose(logs[1][k], v, err_msg=k)


def test_compile_diffnet_keeps_the_names() -> None:
    model, plain = (
        torch.nn.ModuleDict({"net": DiffNet(in_dim=6, residual_layers=2)})
        for _ in range(2)
    )
    names = list(model.state_dict())
    assert compile_diffnet(model) == 1
    assert list(model.state_dict()) == names  # no "_orig_mod."
    plain.load_state_dict(model.state_dict(), strict=True)
    model.load_state_dict(plain.state_dict(), strict=True)


def test_compile_diffnet_many_nets(monkeypatch: pytest.MonkeyPatch) -> None:
    """The compiled code is used in all the modes, also after skip_diffnet."""
    compiled = []

    def backend(graph: torch.fx.GraphModule, _: list) -> Callable:
        def run(*args: torch.Tensor) -> Any:  # noqa: ANN401
            compiled.append(1)
            return graph(*args)

        return run

    # Triton is not needed for this backend
    monkeypatch.setattr("nnsvs.diffsinger.denoiser.find_spec", lambda _: True)
    monkeypatch.setattr(torch, "compile", partial(torch.compile, backend=backend))
    nets = torch.nn.ModuleList(
        DiffNet(
            in_dim=i + 2, encoder_hidden_dim=8, residual_layers=1, residual_channels=4
        )
        for i in range(6)
    )
    compile_diffnet(nets)

    def run_all(length: int) -> int:
        compiled.clear()
        for i, net in enumerate(nets):
            x = torch.randn(2, 1, i + 2, length)
            net(x, torch.tensor([3, 5]), torch.randn(2, 8, length))
        return len(compiled)

    assert run_all(9) == 6
    with skip_diffnet(nets), torch.no_grad():
        assert run_all(9) == 0
    with torch.no_grad():
        assert run_all(11) == 6
    assert run_all(12) == 6


def test_compile_diffnet_without_triton(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nnsvs.diffsinger.denoiser.find_spec", lambda _: None)
    monkeypatch.setattr(torch, "compile", None)
    net = DiffNet(4, encoder_hidden_dim=8, residual_layers=2, residual_channels=8)
    args = torch.randn(2, 1, 4, 12), torch.tensor([1, 3]), torch.randn(2, 8, 12)
    expected = net(*args)
    assert compile_diffnet(net) == 1
    torch.testing.assert_close(net(*args), expected)
