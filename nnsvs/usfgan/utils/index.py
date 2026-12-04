# Copyright 2020 Yi-Chiao Wu (Nagoya University)
#  MIT License (https://opensource.org/licenses/MIT)

"""Indexing-related functions."""

from typing import Literal, overload

import torch
from torch.nn import ConstantPad1d as pad1d


def pd_indexing(
    x: torch.Tensor,
    d: torch.Tensor,
    dilation: int,
    batch_index: torch.Tensor,
    ch_index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pitch-dependent indexing of past and future samples.

    Args:
        x (Tensor): Input feature map (B, C, T).
        d (Tensor): Input pitch-dependent dilated factors (B, 1, T).
        dilation (Int): Dilation size.
        batch_index (Tensor): Batch index
        ch_index (Tensor): Channel index

    Returns:
        Tensor: Past output tensor (B, out_channels, T)
        Tensor: Future output tensor (B, out_channels, T)

    """
    (_, _, batch_length) = d.size()
    dilations = d * dilation

    # get past index
    idxP = torch.arange(-batch_length, 0).float()
    if torch.cuda.is_available():
        idxP = idxP.cuda()
    idxP = torch.add(-dilations, idxP)
    idxP = idxP.round().long()
    maxP = int(-(torch.min(idxP) + batch_length))
    assert maxP >= 0
    idxP = (batch_index, ch_index, idxP)
    # padding past tensor
    xP = pad1d((maxP, 0), 0)(x)

    # get future index
    idxF = torch.arange(0, batch_length).float()
    if torch.cuda.is_available():
        idxF = idxF.cuda()
    idxF = torch.add(dilations, idxF)
    idxF = idxF.round().long()
    maxF = int(torch.max(idxF) - (batch_length - 1))
    assert maxF >= 0
    idxF = (batch_index, ch_index, idxF)
    # padding future tensor
    xF = pad1d((0, maxF), 0)(x)

    return xP[idxP], xF[idxF]


@overload
def index_initial(
    n_batch: int, n_ch: int, tensor: Literal[True] = ...
) -> tuple[torch.Tensor, torch.Tensor]: ...
@overload
def index_initial(
    n_batch: int, n_ch: int, tensor: Literal[False]
) -> tuple[list[list[list[int]]], list[list[list[int]]]]: ...
def index_initial(
    n_batch: int, n_ch: int, tensor: bool = True
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[list[list[list[int]]], list[list[list[int]]]]
):
    """Tensor batch and channel index initialization.

    Args:
        n_batch (Int): Number of batch.
        n_ch (Int): Number of channel.
        tensor (bool): Return tensor or numpy array

    Returns:
        Tensor: Batch index
        Tensor: Channel index

    """
    batch_index = [[[i]] * n_ch for i in range(n_batch)]
    ch_index = [[[i] for i in range(n_ch)]] * n_batch

    if tensor:
        batch_index_t = torch.tensor(batch_index)
        ch_index_t = torch.tensor(ch_index)
        if torch.cuda.is_available():
            batch_index_t = batch_index_t.cuda()
            ch_index_t = ch_index_t.cuda()
        return batch_index_t, ch_index_t
    return batch_index, ch_index
