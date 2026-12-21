"""External lf0 / V/UV for acoustic inference, V/UV phoneme guard."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from nnmnkwii.frontend import merlin as fe
from nnmnkwii.io import hts
from omegaconf import OmegaConf

from nnsvs.acoustic_models import NPSSMDNMultistreamParametricModel
from nnsvs.base import BaseModel
from nnsvs.gen import (
    guard_vuv_by_phone,
    override_vuv,
    predict_acoustic,
    predict_lf0,
)
from nnsvs.svs import SPSVS
from nnsvs.util import MinMaxScaler, StandardScaler

STREAM_SIZES = [4, 1, 1, 3]


class _Noisy(BaseModel):
    """Linear layer + Gaussian noise at inference (draws random numbers like diffusion)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(in_dim, out_dim)

    def forward(
        self, x: torch.Tensor, lengths: object = None, y: object = None
    ) -> torch.Tensor:
        return self.fc(x)

    def inference(self, x: torch.Tensor, lengths: object = None) -> torch.Tensor:
        out = self.fc(x)
        return out + 0.1 * torch.randn_like(out)


def _model(in_dim: int, reduction_factor: int = 1) -> NPSSMDNMultistreamParametricModel:
    torch.manual_seed(0)
    mgc, lf0, vuv, bap = STREAM_SIZES
    model = NPSSMDNMultistreamParametricModel(
        in_dim=in_dim,
        out_dim=sum(STREAM_SIZES),
        stream_sizes=STREAM_SIZES,
        reduction_factor=reduction_factor,
        lf0_model=_Noisy(in_dim, lf0),
        mgc_model=_Noisy(in_dim + 1, mgc),
        bap_model=_Noisy(in_dim + 1, bap),
        vuv_model=_Noisy(in_dim + 1 + bap, vuv),
        in_lf0_idx=0,
        out_lf0_idx=mgc,
    )
    return model.eval()


def _monkeypatched(
    model: NPSSMDNMultistreamParametricModel, x: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Fix lf0 by replacing ``lf0_model.inference`` (the former workaround)."""
    orig = model.lf0_model.inference

    def fixed(xx: torch.Tensor, lengths: object = None) -> torch.Tensor:
        n = xx.shape[1]
        zz = z[:, :n]
        if zz.shape[1] < n:
            zz = torch.cat([zz, zz[:, -1:].expand(1, n - zz.shape[1], 1)], 1)
        return zz

    model.lf0_model.inference = fixed
    try:
        torch.manual_seed(1)
        with torch.no_grad():
            return model.inference(x, [x.shape[1]])[0]
    finally:
        model.lf0_model.inference = orig


@pytest.mark.parametrize("reduction_factor", [1, 2])
def test_external_lf0_matches_monkeypatch(reduction_factor: int) -> None:
    model = _model(6, reduction_factor)
    x = torch.rand(1, 37, 6)
    z = torch.randn(1, 37, 1)
    expected = _monkeypatched(model, x, z)
    torch.manual_seed(1)
    with torch.no_grad():
        out = model.inference(x, [x.shape[1]], lf0=z)[0]
    assert torch.equal(out, expected)
    lf0_idx = STREAM_SIZES[0]
    assert torch.equal(out[0, :, lf0_idx], z[0, :, 0])
    # (B, T) is also accepted
    torch.manual_seed(1)
    with torch.no_grad():
        assert torch.equal(model.inference(x, [x.shape[1]], lf0=z[..., 0])[0], expected)


@pytest.mark.parametrize("reduction_factor", [1, 2])
def test_inference_lf0_matches_full_inference(reduction_factor: int) -> None:
    model = _model(6, reduction_factor)
    x = torch.rand(1, 37, 6)
    torch.manual_seed(3)
    with torch.no_grad():
        full = model.inference(x, [x.shape[1]])[0]
    torch.manual_seed(3)
    lf0 = model.inference_lf0(x, [x.shape[1]])
    assert lf0.shape == (1, 37, 1)
    assert torch.equal(lf0[..., 0], full[..., STREAM_SIZES[0]])


def test_external_lf0_errors() -> None:
    model = _model(6)
    x = torch.rand(1, 10, 6)
    with pytest.raises(ValueError, match="shape"):
        model.inference(x, [10], lf0=torch.zeros(1, 9, 1))
    with pytest.raises(ValueError, match="inference"):
        model(x, [10], torch.zeros(1, 10, sum(STREAM_SIZES)), lf0=torch.zeros(1, 10, 1))


def _gen_setup() -> dict:
    data = Path(__file__).parent / "data"
    binary_dict, numeric_dict = hts.load_question_set(data / "jp_test.hed")
    labels = hts.load(data / "nitech_jp_song070_f001_004.lab")
    in_dim = fe.linguistic_features(
        labels,
        binary_dict,
        numeric_dict,
        add_frame_features=True,
        subphone_features="coarse_coding",
    ).shape[1]
    out_dim = sum(STREAM_SIZES)
    return {
        "device": "cpu",
        "labels": labels,
        "acoustic_model": _model(in_dim),
        "acoustic_config": OmegaConf.create(
            {"stream_sizes": STREAM_SIZES, "has_dynamic_features": [False] * 4}
        ),
        "acoustic_in_scaler": MinMaxScaler(np.zeros(in_dim), np.ones(in_dim)),
        "acoustic_out_scaler": StandardScaler(
            np.full(out_dim, 5.8), np.full(out_dim, 0.04), np.full(out_dim, 0.2)
        ),
        "binary_dict": binary_dict,
        "numeric_dict": numeric_dict,
    }


def test_gen_predict_lf0_roundtrip() -> None:
    kw = _gen_setup()
    lf0_idx = STREAM_SIZES[0]
    torch.manual_seed(5)
    full = predict_acoustic(**kw)
    torch.manual_seed(5)
    lf0 = predict_lf0(**kw)
    assert lf0.shape == (len(full),)
    np.testing.assert_allclose(lf0, full[:, lf0_idx], rtol=0, atol=1e-5)

    # edited lf0 is used as-is and changes the other streams
    edited = lf0 + 0.1
    torch.manual_seed(5)
    out = predict_acoustic(**kw, lf0=edited)
    np.testing.assert_allclose(out[:, lf0_idx], edited, rtol=0, atol=1e-5)
    assert not np.allclose(out[:, :lf0_idx], full[:, :lf0_idx])
    with pytest.raises(ValueError, match="frames"):
        predict_acoustic(**kw, lf0=edited[:-1])


def _labels(phones: list[tuple[str, int]], frame_period: float = 5) -> hts.HTSLabelFile:
    """Labels from (phone, frames) pairs."""
    unit = int(frame_period * 1e4)
    lab = hts.HTSLabelFile()
    t = 0
    for p, n in phones:
        lab.append((t, t + n * unit, f"xx^xx-{p}+xx=xx"))
        t += n * unit
    return lab


def test_guard_vuv_by_phone() -> None:
    phones = [
        ("pau", 10),
        ("k", 12),
        ("a", 40),
        ("sh", 20),
        ("i", 40),
        ("U", 20),
        ("o", 40),
        ("pau", 10),
    ]
    labels = _labels(phones)
    n = sum(f for _, f in phones)
    vuv = np.full((n, 1), 0.5)
    out = guard_vuv_by_phone(vuv, labels)
    assert out.shape == vuv.shape
    assert vuv[0, 0] == 0.5  # not in place
    o = out[:, 0]
    # k (10-22): margin max(3, 12 * 0.25 = 3) = 3
    assert np.all(o[13:19] == 0) and o[12] == 0.5 and o[19] == 0.5
    # a (22-62): margin 10
    assert np.all(o[32:52] == 1) and o[31] == 0.5 and o[52] == 0.5
    # sh (62-82): margin 5
    assert np.all(o[67:77] == 0)
    # upper-case vowel U (122-142) and pau are left to the model
    assert np.all(o[122:142] == 0.5)
    assert np.all(o[:10] == 0.5) and np.all(o[-10:] == 0.5)
    # o before pau (142-182): only the first half (152-162)
    assert np.all(o[152:162] == 1) and np.all(o[162:] == 0.5)
    # palatalised unvoiced consonant
    o2 = guard_vuv_by_phone(np.full(30, 0.5), _labels([("ky", 30)]))
    assert np.all(o2[8:22] == 0)


def test_override_vuv() -> None:
    vuv = np.array([[0.2], [0.8], [0.6], [0.1]], dtype=np.float32)
    out = override_vuv(vuv, np.array([np.nan, 0, 1, np.nan]))
    np.testing.assert_array_equal(out[:, 0], np.array([0.2, 0, 1, 0.1], np.float32))
    assert out.dtype == vuv.dtype
    np.testing.assert_array_equal(
        override_vuv(vuv[:, 0], np.full(4, np.nan)), vuv[:, 0]
    )
    with pytest.raises(ValueError, match="frames"):
        override_vuv(vuv, np.zeros(3))


@pytest.mark.parametrize(
    ("arg", "cfg", "expected"),
    [(None, None, False), (None, True, True), (False, True, False), (True, None, True)],
)
def test_spsvs_vuv_guard_default(
    monkeypatch: pytest.MonkeyPatch, arg: bool | None, cfg: bool | None, expected: bool
) -> None:
    from nnsvs import svs as svs_mod

    seen = {}

    def fake(**kwargs: object) -> tuple:
        seen.update(kwargs)
        return ()

    monkeypatch.setattr(svs_mod, "postprocess_acoustic", fake)
    engine = SPSVS.__new__(SPSVS)
    engine.logger = logging.getLogger("test")
    conf: dict[str, Any] = {"frame_period": 5, "acoustic": {"relative_f0": False}}
    if cfg is not None:
        conf["vuv_guard"] = cfg
    engine.config = OmegaConf.create(conf)
    for name in [
        "device",
        "binary_dict",
        "numeric_dict",
        "acoustic_config",
        "acoustic_out_static_scaler",
        "postfilter_model",
        "postfilter_config",
        "postfilter_out_scaler",
        "sample_rate",
        "feature_type",
    ]:
        setattr(engine, name, None)
    engine.postprocess_acoustic(None, None, vuv_guard=arg)  # ty: ignore[invalid-argument-type]
    assert seen["vuv_guard"] is expected
    assert seen["vuv_override"] is None


def _rest_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """lf0 (with 0 = unvoiced), f0 and score features: note, rest (no F0), note."""
    t = 300
    midi = np.r_[np.full(100, 60.0), np.zeros(100), np.full(100, 67.0)]
    f0 = np.r_[np.full(100, 300.0), np.zeros(100), np.full(100, 380.0)]  # off the score
    f0[40:45] = 0  # unvoiced inside a note (interpolated, not filled)
    lf0 = np.where(f0 > 0, np.log(np.maximum(f0, 1)), 0.0)[:, None]
    return lf0, f0, midi.reshape(t, 1)


def test_continuous_lf0_rest_transition() -> None:
    from nnsvs.data.data_source import _continuous_lf0

    lf0, f0, feats = _rest_case()
    base = _continuous_lf0(lf0.copy(), f0, feats, 0, 200, True, 20)
    ramp = _continuous_lf0(lf0.copy(), f0, feats, 0, 200, True, 20, 50)
    np.testing.assert_array_equal(
        _continuous_lf0(lf0.copy(), f0, feats, 0, 200, True, 20, 0), base
    )
    filled = np.r_[np.zeros(100, bool), np.ones(100, bool), np.zeros(100, bool)]
    np.testing.assert_array_equal(ramp[~filled], base[~filled])  # voiced unchanged
    cent = 1200 / np.log(2)
    assert abs(base[100, 0] - base[99, 0]) * cent > 100  # step of the score fill
    for i in (100, 200):
        assert abs(ramp[i, 0] - ramp[i - 1, 0]) * cent < 1e-6
    # the score F0 is reached 50 ms (10 frames) inside the rest
    np.testing.assert_allclose(ramp[110:190], base[110:190])


def test_smooth_rest_lf0_edges_short_run() -> None:
    from nnsvs.data.data_source import _smooth_rest_lf0_edges

    lf0 = np.r_[np.full(5, 5.0), np.full(4, 6.0), np.full(5, 5.4)]
    filled = np.r_[np.zeros(5, bool), np.ones(4, bool), np.zeros(5, bool)]
    out = _smooth_rest_lf0_edges(lf0, filled, 10)
    np.testing.assert_allclose(out[5:9], 5.0 + 0.4 * np.arange(1, 5) / 5)
    np.testing.assert_array_equal(out[~filled], lf0[~filled])
    # no neighbour at the start: only the right edge is smoothed
    out = _smooth_rest_lf0_edges(lf0[5:], filled[5:], 2)
    assert out[0] == lf0[5] and out[3] == pytest.approx(5.4)
