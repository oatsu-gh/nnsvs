"""Diffusion over a wide stream split into dimension groups.

One :class:`DiffNet` whose ``residual_channels`` are close to its ``in_dim`` cannot
carry every input dim through its ReLU'd 1x1 projections: on the llsm ``src`` stream
(233 dims, 256 channels) a third of the dims get ~0 input weights. Their noise is then
never predicted, so (with noise prediction) they are sampled as white noise, which is
heard as an "underwater" voice. Here each group of dims gets its own denoiser (and its
own :class:`GaussianDiffusion`); all groups share one encoder. A group without a
denoiser is regressed from the encoder output instead.
"""

import torch
from torch import nn

from nnsvs.base import BaseModel, Lengths, PredictionType
from nnsvs.diffsinger.diffusion import GaussianDiffusion


def _group_index(ranges: list[list[int]]) -> list[int]:
    return [i for start, end in ranges for i in range(start, end)]


class GroupedDiffusion(BaseModel):
    """Per-group diffusion (or regression) with a shared encoder.

    Args:
        in_dim (int): Input dimension (of the encoder).
        out_dim (int): Output dimension (sum of the groups).
        groups (list): Per group, a list of ``[start, end)`` dim ranges. The groups
            must cover ``range(out_dim)`` exactly once.
        denoise_fns (list): Per group, a denoiser whose ``in_dim`` is the group size,
            or ``None`` to regress the group (L1/L2 on the normalized features).
        encoder (nn.Module): Shared encoder; its output is the denoisers' condition.
        cond_dim (int): Output dimension of the encoder.
        regression_hidden_dim (int): Hidden channels of the regression heads.
        **diffusion_kwargs: Passed to each :class:`GaussianDiffusion`
            (``K_step``, ``schedule_type``, ``scheduler_params``, ``norm_scale``, ...).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        groups: list[list[list[int]]],
        denoise_fns: list[nn.Module | None],
        encoder: nn.Module,
        cond_dim: int = 256,
        regression_hidden_dim: int = 256,
        **diffusion_kwargs,  # noqa: ANN003
    ) -> None:
        super().__init__()
        assert len(groups) == len(denoise_fns), "groups and denoise_fns differ"
        index = [_group_index(g) for g in groups]
        assert sorted(i for idx in index for i in idx) == list(range(out_dim)), (
            "groups must cover range(out_dim) exactly once"
        )
        assert encoder.in_dim == in_dim, "encoder.in_dim does not match in_dim"
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.encoder = encoder
        for i, idx in enumerate(index):
            self.register_buffer(f"index_{i}", torch.tensor(idx), persistent=False)
        self.num_groups = len(index)
        self.models = nn.ModuleList()
        for idx, fn in zip(index, denoise_fns, strict=True):
            if fn is None:
                self.models.append(
                    nn.Sequential(
                        nn.Conv1d(cond_dim, regression_hidden_dim, 5, padding=2),
                        nn.ReLU(),
                        nn.Conv1d(regression_hidden_dim, len(idx), 1),
                    )
                )
            else:
                self.models.append(
                    GaussianDiffusion(cond_dim, len(idx), fn, **diffusion_kwargs)
                )

    def prediction_type(self) -> PredictionType:
        return PredictionType.DIFFUSION

    def _index(self, i: int) -> torch.Tensor:
        return getattr(self, f"index_{i}")

    def forward(
        self,
        cond: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(target, prediction)`` of shape (B, T, out_dim): the noise and
        the predicted noise for diffusion groups, the features and the regressed
        features for regression groups."""
        assert y is not None, "y is required for training"
        h = self.encoder(cond, lengths)
        target, pred = torch.empty_like(y), torch.empty_like(y)
        for i, m in enumerate(self.models):
            idx = self._index(i)
            if isinstance(m, GaussianDiffusion):
                t_, p_ = m(h, lengths, y[:, :, idx])
            else:
                t_, p_ = y[:, :, idx], m(h.transpose(1, 2)).transpose(1, 2)
            target[:, :, idx] = t_.to(y.dtype)
            pred[:, :, idx] = p_.to(y.dtype)
        return target, pred

    def estimate_x0(
        self, h: torch.Tensor, y: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """See :meth:`GaussianDiffusion.estimate_x0`. All groups must be diffusion."""
        out = torch.empty_like(y)
        for i, m in enumerate(self.models):
            if not isinstance(m, GaussianDiffusion):
                raise TypeError("estimate_x0 does not support regression groups")
            idx = self._index(i)
            x0 = m.estimate_x0(h, y[:, :, idx], t, noise[:, :, idx])
            out[:, :, idx] = x0.to(y.dtype)
        return out

    def inference(
        self, cond: torch.Tensor, lengths: Lengths | None = None
    ) -> torch.Tensor:
        h = self.encoder(cond, lengths)
        out = h.new_zeros(h.shape[0], h.shape[1], self.out_dim)
        for i, m in enumerate(self.models):
            if isinstance(m, GaussianDiffusion):
                out[:, :, self._index(i)] = m.inference(h, lengths)
            else:
                out[:, :, self._index(i)] = m(h.transpose(1, 2)).transpose(1, 2)
        return out
