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
