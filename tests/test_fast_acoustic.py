import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils import data as data_utils

from nnsvs.diffsinger.denoiser import DiffNet, skip_diffnet
from nnsvs.train_util import (
    ShuffleBatchSampler,
    collate_fn_default,
    iter_batches,
    save_checkpoint,
)


def test_diffnet_channels_last() -> None:
    torch.manual_seed(0)
    net = DiffNet(
        in_dim=6, encoder_hidden_dim=8, residual_layers=5, residual_channels=16
    )
    torch.nn.init.normal_(net.output_projection.weight)  # zeros by default
    x, t, cond = torch.randn(2, 1, 6, 40), torch.tensor([3, 50]), torch.randn(2, 8, 40)
    outs, grads = [], []
    for channels_last in (False, True):
        net.channels_last = channels_last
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
