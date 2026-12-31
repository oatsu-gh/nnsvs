import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from importlib.util import find_spec
from math import sqrt
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class Mish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(F.softplus(x))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# NOTE: args are forwarded to nn.Conv1d as is
def Conv1d(*args: Any, **kwargs: Any) -> nn.Conv1d:  # noqa: ANN401
    layer = nn.Conv1d(*args, **kwargs)
    nn.init.kaiming_normal_(layer.weight)
    return layer


# NOTE: not TorchScript-compiled; torch.jit.script is unavailable on some Python 3.14 builds
def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class ResidualBlock(nn.Module):
    def __init__(
        self, encoder_hidden: int, residual_channels: int, dilation: int
    ) -> None:
        super().__init__()
        self.dilated_conv = Conv1d(
            residual_channels,
            2 * residual_channels,
            3,
            padding=dilation,
            dilation=dilation,
        )
        self.diffusion_projection = nn.Linear(residual_channels, residual_channels)
        self.conditioner_projection = Conv1d(encoder_hidden, 2 * residual_channels, 1)
        self.output_projection = Conv1d(residual_channels, 2 * residual_channels, 1)

    def forward(
        self, x: torch.Tensor, conditioner: torch.Tensor, diffusion_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        diffusion_step = self.diffusion_projection(diffusion_step).unsqueeze(-1)
        conditioner = self.conditioner_projection(conditioner)
        y = x + diffusion_step

        y = self.dilated_conv(y) + conditioner

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)

        y = self.output_projection(y)
        residual, skip = torch.chunk(y, 2, dim=1)
        return (x + residual) / sqrt(2.0), skip


def _conv_channels_last(m: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    """``m(x)`` as a channels_last conv2d. x: [B, C, 1, T]"""
    weight = m.weight.unsqueeze(2).contiguous(memory_format=torch.channels_last)
    return F.conv2d(
        x, weight, m.bias, padding=(0, int(m.padding[0])), dilation=(1, m.dilation[0])
    )


class DiffNet(nn.Module):
    #: The faster computation (same outputs). See :func:`compile_diffnet`.
    fast_forward: Callable[..., torch.Tensor] | None = None
    #: See :func:`skip_diffnet`.
    skip: bool = False

    def __init__(
        self,
        in_dim: int = 80,
        encoder_hidden_dim: int = 256,
        residual_layers: int = 20,
        residual_channels: int = 256,
        dilation_cycle_length: int = 4,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim

        self.input_projection = Conv1d(in_dim, residual_channels, 1)
        self.diffusion_embedding = SinusoidalPosEmb(residual_channels)
        dim = residual_channels
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), Mish(), nn.Linear(dim * 4, dim)
        )
        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    encoder_hidden_dim,
                    residual_channels,
                    2 ** (i % dilation_cycle_length),
                )
                for i in range(residual_layers)
            ]
        )
        self.skip_projection = Conv1d(residual_channels, residual_channels, 1)
        self.output_projection = Conv1d(residual_channels, in_dim, 1)
        nn.init.zeros_(self.output_projection.weight)

    def forward(
        self, spec: torch.Tensor, diffusion_step: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """:param spec: [B, 1, M, T]
        :param diffusion_step: [B, 1]
        :param cond: [B, M, T]
        :return:
        """
        if self.skip:
            return torch.zeros_like(spec)
        if self.fast_forward is not None:
            return self.fast_forward(spec, diffusion_step, cond)
        x = spec[:, 0]
        x = self.input_projection(x)  # x [B, residual_channel, T]

        x = F.relu(x)
        diffusion_step = self.diffusion_embedding(diffusion_step)
        diffusion_step = self.mlp(diffusion_step)
        skip = []
        for _, layer in enumerate(self.residual_layers):
            x, skip_connection = layer(x, cond, diffusion_step)
            skip.append(skip_connection)

        x = torch.sum(torch.stack(skip), dim=0) / sqrt(len(self.residual_layers))
        x = self.skip_projection(x)
        x = F.relu(x)
        x = self.output_projection(x)  # [B, 80, T]
        return x[:, None, :, :]

    def _forward_channels_last(
        self, spec: torch.Tensor, diffusion_step: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """Same as :meth:`forward`, without the layout conversions of conv1d (cuDNN
        converts the input and the output of each AMP conv1d to NHWC and back)."""
        conv = _conv_channels_last
        memory_format = torch.channels_last
        x = spec[:, 0].unsqueeze(2).contiguous(memory_format=memory_format)
        x = F.relu(conv(self.input_projection, x))
        cond = cond.unsqueeze(2).contiguous(memory_format=memory_format)
        step = self.mlp(self.diffusion_embedding(diffusion_step))
        skips = torch.zeros((), device=x.device, dtype=x.dtype)
        for layer in self.residual_layers:
            assert isinstance(layer, ResidualBlock)
            y = x + layer.diffusion_projection(step)[:, :, None, None]
            y = conv(layer.dilated_conv, y) + conv(layer.conditioner_projection, cond)
            gate, filter = torch.chunk(y, 2, dim=1)
            y = conv(layer.output_projection, torch.sigmoid(gate) * torch.tanh(filter))
            residual, skip = torch.chunk(y, 2, dim=1)
            x = (x + residual) / sqrt(2.0)
            skips = skips + skip
        x = F.relu(conv(self.skip_projection, skips / sqrt(len(self.residual_layers))))
        return conv(self.output_projection, x).squeeze(2)[:, None]


@contextmanager
def skip_diffnet(model: nn.Module) -> Generator[None]:
    """All the :class:`DiffNet` in the model return zeros without the computation, for
    the forward passes that need only the other modules."""
    nets = [m for m in model.modules() if isinstance(m, DiffNet)]
    for m in nets:
        m.skip = True
    try:
        yield
    finally:
        for m in nets:
            m.skip = False


def compile_diffnet(model: nn.Module) -> int:
    """Make all the :class:`DiffNet` in the model faster on CUDA: channels_last and
    ``torch.compile``. The weights and the state dict are unchanged.

    Without Triton, which ``torch.compile`` needs on CUDA (e.g. on Windows), only
    channels_last is used.

    Returns:
        int: The number of the modules.
    """
    nets = [m for m in model.modules() if isinstance(m, DiffNet)]
    # NOTE: all the nets share the code, so its limit (8) is reached with several nets in
    # the train and eval modes. PyTorch then silently runs without the compiled code.
    config = torch._dynamo.config
    limit = max(config.recompile_limit, 8 * len(nets))
    config.recompile_limit = limit  # ty: ignore[invalid-assignment]
    has_triton = find_spec("triton") is not None
    for m in nets:
        m.fast_forward = m._forward_channels_last
        if has_triton:
            m.fast_forward = torch.compile(m.fast_forward, dynamic=True)
    return len(nets)
