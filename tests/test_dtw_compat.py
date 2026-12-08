import sys
from pathlib import Path

import numpy as np  # ty: ignore[import-not-found]
import pytest  # ty: ignore[import-not-found]

sys.path.insert(0, str(Path(__file__).parents[1] / "recipes/_common/no2/utils"))

import dtw_compat  # ty: ignore[import-not-found]


def test_librosa_dtw_passes_check() -> None:
    assert dtw_compat.check_dtw(dtw_compat.librosa_dtw)


def test_librosa_dtw_path_is_valid() -> None:
    x = [1, 6, 6, 33, 35, 2]
    y = [1, 6, 33, 35, 35, 2, 2]
    d, path = dtw_compat.librosa_dtw(x, y)
    assert path[0] == (0, 0) and path[-1] == (len(x) - 1, len(y) - 1)
    steps = np.diff(np.array(path), axis=0)
    assert ((steps >= 0) & (steps <= 1)).all() and (steps.sum(axis=1) > 0).all()
    assert d == sum(abs(x[i] - y[j]) for i, j in path)


def test_get_dtw_keeps_a_working_fastdtw(monkeypatch: pytest.MonkeyPatch) -> None:
    def good(
        x: list[int], y: list[int], radius: int = 1
    ) -> tuple[float, list[tuple[int, int]]]:
        return 0.0, [(i, i) for i in range(len(x))]

    import fastdtw  # ty: ignore[import-not-found]

    monkeypatch.setattr(fastdtw, "fastdtw", good)
    assert dtw_compat.get_dtw() is good


def test_get_dtw_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    import fastdtw  # ty: ignore[import-not-found]

    def bad(
        x: list[int], y: list[int], radius: int = 1
    ) -> tuple[float, list[tuple[int, int]]]:
        return 0.0, [(0, 0), (1, 1), (1, 2)]

    monkeypatch.setattr(fastdtw, "fastdtw", bad)
    with pytest.warns(UserWarning):
        assert dtw_compat.get_dtw() is dtw_compat.librosa_dtw
