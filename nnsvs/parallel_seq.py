"""Sequence encoders that run in parallel over time (drop-in for the LSTM encoders).

The packed cuDNN LSTM launches kernels per time step, which bounds the training speed
on GPU. The encoders here replace the LSTM part of :class:`nnsvs.model.FFConvLSTM`
and :class:`nnsvs.acoustic_models.BiLSTMResF0NonAttentiveDecoder` with layers whose
number of kernel launches does not depend on the sequence length:

- ``mingru``: bidirectional minGRU (Feng et al., 2024, "Were RNNs All We Needed?")
  computed by a log-space parallel scan (cumsum + logcumsumexp)
- ``conformer``: self-attention (``scaled_dot_product_attention``, rotary position)
  + depthwise convolution
- ``conv``: dilated gated depthwise convolutions only

All the layers are masked by the lengths: padded frames do not change the output of
the valid frames (except BatchNorm statistics in training, as in FFConvLSTM).
"""

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from nnsvs.acoustic_models.tacotron_f0 import BiLSTMResF0NonAttentiveDecoder
from nnsvs.base import BaseModel, Lengths, PredictionType
from nnsvs.cuda_graph import is_capturing
from nnsvs.model import MDNOutput
from nnsvs.util import init_weights

__all__ = ["FFConvSeq", "SeqResF0NonAttentiveDecoder", "SeqStack"]

SEQ_TYPES = ("mingru", "conformer", "conv")


def length_mask(lengths: Lengths, x: torch.Tensor) -> torch.Tensor:
    """(B, T, 1) float mask of the valid frames of ``x`` (B, T, C)."""
    if not isinstance(lengths, torch.Tensor):
        lengths = torch.tensor([int(n) for n in lengths])
    lengths = lengths.to(x.device)
    steps = torch.arange(x.size(1), device=x.device)
    return (steps[None, :] < lengths[:, None]).unsqueeze(-1).to(x.dtype)


def _log_g(x: torch.Tensor) -> torch.Tensor:
    """log of g(x) = x + 0.5 (x >= 0), sigmoid(x) (x < 0): a positive activation."""
    return torch.where(x >= 0, torch.log(F.relu(x) + 0.5), -F.softplus(-x))


def min_gru_scan(k: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """minGRU over time with h_0 = 0, in parallel (Heinsen's log-space scan).

    h_t = (1 - z_t) h_{t-1} + z_t g(k_h), z_t = sigmoid(k_z)

    Args:
        k (torch.Tensor): (B, T, 2H) pre-activations, [k_z, k_h]
        mask (torch.Tensor): (B, T, 1) valid frames; masked frames keep h unchanged

    Returns:
        torch.Tensor: (B, T, H) hidden states
    """
    k = k.float()
    k_z, k_h = k.chunk(2, dim=-1)
    valid = mask.bool()
    # masked frames: z = 0 (h_t = h_{t-1}); a finite fill keeps the gradient finite
    log_coeffs = (-F.softplus(k_z)).masked_fill(~valid, 0.0)
    log_values = (-F.softplus(-k_z) + _log_g(k_h)).masked_fill(~valid, -1e4)
    a_star = torch.cumsum(log_coeffs, dim=1)
    log_h = a_star + torch.logcumsumexp(log_values - a_star, dim=1)
    return torch.exp(log_h)


class BiMinGRU(nn.Module):
    """Bidirectional minGRU. Output: (B, T, 2 * hidden_dim)."""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, 4 * hidden_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        k_fwd, k_bwd = self.proj(x).chunk(2, dim=-1)
        h_fwd = min_gru_scan(k_fwd, mask)
        # pads come first after the flip: h stays 0 until the last valid frame
        h_bwd = min_gru_scan(k_bwd.flip(1), mask.flip(1)).flip(1)
        return torch.cat([h_fwd, h_bwd], dim=-1).to(x.dtype)


def _rotary(x: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding of (B, H, T, D) (positions from the first frame)."""
    T, D = x.size(-2), x.size(-1)
    inv_freq = 10000.0 ** (-torch.arange(0, D, 2, device=x.device).float() / D)
    angle = torch.arange(T, device=x.device).float()[:, None] * inv_freq[None, :]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class SelfAttention(nn.Module):
    """Multi-head self-attention with rotary positions and a key padding mask."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert dim % num_heads == 0 and (dim // num_heads) % 2 == 0
        self.num_heads = num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = (
            self.qkv(x).view(B, T, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        )  # 3 x (B, H, T, D)
        key_mask = mask.bool().view(B, 1, 1, T)
        y = F.scaled_dot_product_attention(
            _rotary(q),
            _rotary(k),
            v,
            attn_mask=key_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class ConvModule(nn.Module):
    """Pointwise GLU -> depthwise (dilated) conv -> SiLU -> pointwise."""

    def __init__(self, dim: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.pw_in = nn.Linear(dim, 2 * dim)
        self.dw = nn.Conv1d(
            dim,
            dim,
            kernel_size,
            padding=(kernel_size - 1) // 2 * dilation,
            dilation=dilation,
            groups=dim,
        )
        self.pw_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.pw_in(x), dim=-1) * mask
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        return self.pw_out(F.silu(h))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MinGRUMixer(nn.Module):
    """BiMinGRU (hidden dim // 2 per direction) + output projection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        assert dim % 2 == 0
        self.rnn = BiMinGRU(dim, dim // 2)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.out(self.rnn(x, mask))


class PreNormResidual(nn.Module):
    """x + dropout(fn(LayerNorm(x), mask))"""

    def __init__(self, dim: int, fn: nn.Module, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.fn(self.norm(x), mask))


class SeqStack(nn.Module):
    """Stack of pre-LN residual blocks over (B, T, dim), masked by the lengths.

    Block types (``seq_type``):

    - ``mingru``: [BiMinGRU, FFN]
    - ``conformer``: [self-attention, conv, FFN]
    - ``conv``: [dilated conv (dilation 2 ** (i % dilation_cycle)), FFN]

    The FFN is omitted when ``ffn_mult`` is 0. The output is masked after each block.
    """

    def __init__(
        self,
        dim: int,
        num_layers: int = 2,
        seq_type: str = "mingru",
        num_heads: int = 2,
        kernel_size: int = 9,
        dilation_cycle: int = 6,
        ffn_mult: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert seq_type in SEQ_TYPES, f"seq_type must be one of {SEQ_TYPES}"
        self.blocks = nn.ModuleList()
        for i in range(num_layers):
            subs: list[nn.Module] = []
            if seq_type == "mingru":
                subs.append(MinGRUMixer(dim))
            elif seq_type == "conformer":
                subs += [SelfAttention(dim, num_heads), ConvModule(dim, kernel_size)]
            else:
                subs.append(ConvModule(dim, kernel_size, 2 ** (i % dilation_cycle)))
            if ffn_mult > 0:
                subs.append(FeedForward(dim, ffn_mult * dim, dropout))
            self.blocks.append(
                nn.ModuleList(PreNormResidual(dim, sub, dropout) for sub in subs)
            )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x * mask
        for block in self.blocks:
            for sub in cast(nn.ModuleList, block):
                x = sub(x, mask)
            x = x * mask
        return self.final_norm(x) * mask


class ConvFront(nn.Module):
    """The 3-layer conv (k=7) + BatchNorm + ReLU of FFConvLSTM, with zero padding and
    masking instead of reflection padding (padding-invariant)."""

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int = 3) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            nn.Conv1d(in_dim if i == 0 else hidden_dim, hidden_dim, 7, padding=3)
            for i in range(num_layers)
        )
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in self.convs)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.transpose(1, 2)
        h = x.transpose(1, 2) * m
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = F.relu(norm(conv(h))) * m
        return h.transpose(1, 2)


def _embed_phonemes(
    model: Any,  # noqa: ANN401  # FFConvSeq / SeqResF0NonAttentiveDecoder
    x: torch.Tensor,
) -> torch.Tensor:
    """Phoneme one-hot -> embedding (same as FFConvLSTM)."""
    x_first, x_ph_onehot, x_last = torch.split(
        x,
        [
            model.in_ph_start_idx,
            model.num_vocab,
            model.in_dim - model.num_vocab - model.in_ph_start_idx,
        ],
        dim=-1,
    )
    # Make sure to have one-hot vector
    assert is_capturing(x_ph_onehot) or (x_ph_onehot.sum(-1) <= 1).all()
    x_ph = torch.argmax(x_ph_onehot, dim=-1)
    return model.emb(x_ph) + model.fc_in(torch.cat([x_first, x_last], dim=-1))


class FFConvSeq(BaseModel):
    """FFN + Conv1d + a time-parallel sequence stack (drop-in for FFConvLSTM).

    The FFN / conv part is the same as :class:`nnsvs.model.FFConvLSTM` (with masked
    zero padding); the LSTM is replaced by :class:`SeqStack`.

    Args:
        in_dim (int): the dimension of the input
        ff_hidden_dim (int): the dimension of the hidden state of the FFN
        conv_hidden_dim (int): the dimension of the hidden state of the conv1d
        out_dim (int): the dimension of the output
        seq_type (str): ``mingru``, ``conformer`` or ``conv`` (see SeqStack)
        seq_dim (int): the dimension of the sequence stack
        num_seq_layers (int): the number of blocks of the sequence stack
        num_heads (int): attention heads (conformer)
        kernel_size (int): depthwise conv kernel size (conformer / conv)
        dilation_cycle (int): dilation 2 ** (i % dilation_cycle) (conv)
        ffn_mult (int): FFN hidden size / seq_dim (0: no FFN)
        dropout (float): dropout rate
        init_type (str): weight initialization of the FFN / conv / output layers
        in_ph_start_idx (int): the start index of phoneme identity in a hed file
        in_ph_end_idx (int): the end index of phoneme identity in a hed file
        embed_dim (int): the dimension of the phoneme embedding
    """

    def __init__(
        self,
        in_dim: int,
        ff_hidden_dim: int = 512,
        conv_hidden_dim: int = 256,
        out_dim: int = 67,
        seq_type: str = "mingru",
        seq_dim: int = 256,
        num_seq_layers: int = 2,
        num_heads: int = 2,
        kernel_size: int = 9,
        dilation_cycle: int = 6,
        ffn_mult: int = 2,
        dropout: float = 0.0,
        init_type: str = "none",
        in_ph_start_idx: int = 1,
        in_ph_end_idx: int = 50,
        embed_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.in_ph_start_idx = in_ph_start_idx
        self.in_ph_end_idx = in_ph_end_idx
        self.num_vocab = in_ph_end_idx - in_ph_start_idx
        self.embed_dim = embed_dim

        if embed_dim is not None:
            assert in_dim > self.num_vocab
            self.emb = nn.Embedding(self.num_vocab, embed_dim)
            self.fc_in = nn.Linear(in_dim - self.num_vocab, embed_dim)
            ff_in_dim = embed_dim
        else:
            ff_in_dim = in_dim
        self.ff = nn.Sequential(
            nn.Linear(ff_in_dim, ff_hidden_dim),
            nn.ReLU(),
            nn.Linear(ff_hidden_dim, ff_hidden_dim),
            nn.ReLU(),
            nn.Linear(ff_hidden_dim, ff_hidden_dim),
            nn.ReLU(),
        )
        self.conv = ConvFront(ff_hidden_dim, conv_hidden_dim)
        self.fc_seq = nn.Linear(conv_hidden_dim, seq_dim)
        self.fc = nn.Linear(seq_dim, out_dim)
        # the sequence stack keeps its own (PyTorch default) initialization
        init_weights(self, init_type)
        self.seq = SeqStack(
            seq_dim,
            num_seq_layers,
            seq_type,
            num_heads,
            kernel_size,
            dilation_cycle,
            ffn_mult,
            dropout,
        )

    def prediction_type(self) -> PredictionType:
        return PredictionType.DETERMINISTIC

    def forward(
        self,
        x: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if lengths is None:
            lengths = [x.size(1)] * x.size(0)
        mask = length_mask(lengths, x)
        if self.embed_dim is not None:
            x = _embed_phonemes(self, x)
        out = self.conv(self.ff(x), mask)
        out = self.seq(self.fc_seq(out), mask)
        return self.fc(out)


class SeqResF0NonAttentiveDecoder(BiLSTMResF0NonAttentiveDecoder):
    """BiLSTMResF0NonAttentiveDecoder whose encoder LSTM is replaced by SeqStack.

    The autoregressive decoder (pre-net + LSTMCell) is kept as is: its training path
    (teacher forcing without zoneout) is already a single fused LSTM over T / r.

    Args:
        seq_type, seq_dim, num_seq_layers, num_heads, kernel_size, dilation_cycle,
        ffn_mult: see :class:`FFConvSeq` (``seq_dim`` replaces 2 * lstm_hidden_dim)
        **kwargs: the other arguments of BiLSTMResF0NonAttentiveDecoder
            (``lstm_hidden_dim`` / ``num_lstm_layers`` are not accepted)
    """

    def __init__(
        self,
        seq_type: str = "mingru",
        seq_dim: int = 128,
        num_seq_layers: int = 2,
        num_heads: int = 2,
        kernel_size: int = 9,
        dilation_cycle: int = 6,
        ffn_mult: int = 2,
        **kwargs: Any,  # noqa: ANN401  # forwarded to BiLSTMResF0NonAttentiveDecoder
    ) -> None:
        assert seq_dim % 2 == 0
        for key in ("lstm_hidden_dim", "num_lstm_layers"):
            assert key not in kwargs, f"{key} is not used; set seq_dim instead"
        # the decoder input dim is 2 * lstm_hidden_dim + 1 = seq_dim + 1
        super().__init__(lstm_hidden_dim=seq_dim // 2, num_lstm_layers=1, **kwargs)
        del self.lstm
        ff_hidden_dim = kwargs.get("ff_hidden_dim", 2048)
        conv_hidden_dim = kwargs.get("conv_hidden_dim", 1024)
        self.conv = ConvFront(ff_hidden_dim + 1, conv_hidden_dim)
        self.fc_seq = nn.Linear(conv_hidden_dim, seq_dim)
        init_weights(self.conv, kwargs.get("init_type", "none"))
        init_weights(self.fc_seq, kwargs.get("init_type", "none"))
        self.seq = SeqStack(
            seq_dim,
            num_seq_layers,
            seq_type,
            num_heads,
            kernel_size,
            dilation_cycle,
            ffn_mult,
            kwargs.get("dropout", 0.0),
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | MDNOutput, torch.Tensor]:
        self._set_lf0_params()
        lf0_score = x[:, :, self.in_lf0_idx].unsqueeze(-1)
        if lengths is None:
            lengths = [x.size(1)] * x.size(0)
        mask = length_mask(lengths, x)
        if self.embed_dim is not None:
            x = _embed_phonemes(self, x)

        out = torch.cat([self.ff(x), lf0_score], dim=-1)
        out = self.seq(self.fc_seq(self.conv(out, mask)), mask)
        # the decoder also gets the lf0 score
        out = torch.cat([out, lf0_score], dim=-1)
        if isinstance(lengths, torch.Tensor):
            lengths = lengths.to("cpu")
        return self.decoder(out, lengths, y)
