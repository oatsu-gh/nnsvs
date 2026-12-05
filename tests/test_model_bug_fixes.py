"""Regression tests for fixed bugs in model-side modules."""

import warnings
from typing import Any

import pytest
import torch

from nnsvs.acoustic_models.sinsy import ResSkipF0FFConvLSTM
from nnsvs.acoustic_models.util import pad_inference
from nnsvs.base import BaseModel
from nnsvs.diffsinger.fs2 import CustomSwish
from nnsvs.diffsinger.pe import PitchExtractorWrapper
from nnsvs.model import FFConvLSTM
from nnsvs.postfilters import MultistreamConv2dPostFilter, MultistreamPostFilter
from nnsvs.usfgan.models.generator import (
    CascadeHnUSFGANGenerator,
    ParallelHnUSFGANGenerator,
)


def test_multistream_postfilter_5_streams() -> None:
    stream_sizes = [60, 1, 1, 5, 1]
    model = MultistreamPostFilter(None, None, None, stream_sizes)
    x = torch.rand(2, 10, sum(stream_sizes))
    assert torch.equal(model(x), x)


def test_multistream_postfilter_with_conv2d_inference() -> None:
    mgc_pf = MultistreamConv2dPostFilter(channels=4, stream_sizes=(8, 20, 30))
    model = MultistreamPostFilter(mgc_pf, None, None, [60, 1, 1, 5])
    with torch.no_grad():
        y = model.inference(torch.rand(2, 10, 67), torch.tensor([10, 10]))
    assert y.shape == (2, 10, 67)


@pytest.mark.parametrize("cls", [CascadeHnUSFGANGenerator, ParallelHnUSFGANGenerator])
def test_hn_usfgan_generator_default_params(cls: type) -> None:
    cls()


def test_pitch_extractor_wrapper_forward() -> None:
    model = PitchExtractorWrapper(pitch_type="log", hidden_size=32)
    with torch.no_grad():
        y = model(torch.randn(2, 20, 80))
    assert y.shape == (2, 20)


def test_custom_swish_backward() -> None:
    x = torch.randn(8, requires_grad=True)
    with warnings.catch_warnings():
        # ``ctx.saved_variables`` is deprecated and emits a warning
        warnings.simplefilter("error")
        CustomSwish()(x).sum().backward()
    xd = x.detach().requires_grad_()
    (xd * torch.sigmoid(xd)).sum().backward()
    assert x.grad is not None and xd.grad is not None
    assert torch.allclose(x.grad, xd.grad)


class _LengthRecorder(BaseModel):
    def __init__(self) -> None:
        super().__init__()
        self.seen_len = -1

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.seen_len = x.shape[1]
        return x


@pytest.mark.parametrize(
    ("T", "reduction_factor", "expected"), [(6, 1, 6), (6, 2, 6), (6, 4, 8)]
)
def test_pad_inference_no_extra_padding(
    T: int, reduction_factor: int, expected: int
) -> None:
    model = _LengthRecorder()
    x = torch.randn(1, T, 3)
    out = pad_inference(model, x, torch.tensor([T]), reduction_factor)
    assert model.seen_len == expected
    assert isinstance(out, torch.Tensor)
    assert torch.equal(out, x)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_ffconvlstm_bidirectional_arg(bidirectional: bool) -> None:
    kwargs: dict[str, Any] = {
        "in_dim": 10,
        "out_dim": 5,
        "ff_hidden_dim": 8,
        "conv_hidden_dim": 8,
        "lstm_hidden_dim": 8,
        "bidirectional": bidirectional,
    }
    x, lengths = torch.randn(2, 12, 10), torch.tensor([12, 12])
    for model in [
        FFConvLSTM(**kwargs),
        ResSkipF0FFConvLSTM(**kwargs, in_lf0_idx=0, out_lf0_idx=0),
    ]:
        assert model.lstm.bidirectional == bidirectional
        y = model(x, lengths)
        y = y[0] if isinstance(y, tuple) else y
        assert y.shape == (2, 12, 5)
