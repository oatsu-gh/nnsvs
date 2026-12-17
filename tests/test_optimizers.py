import torch

from nnsvs import optimizers
from nnsvs.train_util import optimizer_step


def test_adamc_schedulefree_plus_paper() -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = optimizers.AdamCScheduleFreePlusPaper(model.parameters(), lr=0.5)
    x = torch.randn(64, 4)
    y = x @ torch.tensor([[1.0], [-2.0], [0.5], [3.0]])
    losses = []
    for _ in range(200):
        opt.train()
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer_step(opt, loss)
        opt.eval()
        with torch.no_grad():
            losses.append(torch.nn.functional.mse_loss(model(x), y).item())
    assert losses[-1] < 0.05 * losses[0]


def test_lr_scheduler_null_keeps_lr() -> None:
    from omegaconf import OmegaConf

    from nnsvs.train_util import _instantiate_lr_scheduler

    opt = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=0.1)
    for cfg in (None, OmegaConf.create({"name": None})):
        sched = _instantiate_lr_scheduler(opt, cfg)
        for _ in range(3):
            sched.step()
        assert sched.get_last_lr() == [0.1]
    cfg = OmegaConf.create({"name": "StepLR", "params": {"step_size": 1, "gamma": 0.5}})
    sched = _instantiate_lr_scheduler(opt, cfg)
    sched.step()
    assert sched.get_last_lr() == [0.05]
