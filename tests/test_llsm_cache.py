from pathlib import Path

import numpy as np
import pytest

from nnsvs.data.data_source import LLSMAcousticSource, _fit_length


def _source(cache_dir: Path) -> LLSMAcousticSource:
    src = LLSMAcousticSource.__new__(LLSMAcousticSource)  # no question set needed
    src.cache_dir = cache_dir
    src.f0_range_margin = (9.0, 4.0)
    src.f0_extractor = "harvest"
    src.sample_rate = 48000
    src.frame_period = 5
    src.f0_floor = src.f0_ceil = None
    return src


def _save(path: Path, margin: tuple[float, float]) -> None:
    np.savez(
        path,
        f0=np.array([0.0, 220.0]),
        hnr=np.array([1.0, 20.0]),
        f0_range_margin=np.asarray(margin),
        f0_extractor="harvest",
        sample_rate=48000,
        frame_period=5.0,
    )


def test_load_cache(tmp_path: Path) -> None:
    src = _source(tmp_path)
    assert src._load_cache("a/u1.wav") is None  # missing: computed as before
    _save(tmp_path / "u1.npz", (9, 4))
    c = src._load_cache("a/u1.wav")
    assert c is not None and c["f0"][1] == 220
    _save(tmp_path / "u2.npz", (6, 2))
    with pytest.warns(UserWarning):
        assert src._load_cache("a/u2.wav") is None
    src.cache_dir = None
    assert src._load_cache("a/u1.wav") is None


def test_fit_length() -> None:
    assert _fit_length(np.array([1.0, 2.0, 3.0]), 2, 0).tolist() == [1, 2]
    assert _fit_length(np.array([1.0]), 3, -np.inf).tolist() == [1, -np.inf, -np.inf]
