"""DTW that works around a broken fastdtw (https://github.com/slaypni/fastdtw/issues/46).

``get_dtw`` returns fastdtw's ``fastdtw`` when it passes ``check_dtw``. Otherwise it
tries the pure Python implementation (``fastdtw.fastdtw.fastdtw``) and finally an exact
DTW by ``librosa.sequence.dtw``. All of them are called as ``dtw(x, y, radius=...)`` and
return ``(distance, [(i, j), ...])``.
"""

import warnings
from collections.abc import Callable, Sequence

import numpy as np

DtwFunc = Callable[..., tuple[float, list[tuple[int, int]]]]


def check_dtw(dtw: DtwFunc) -> bool:
    """Whether dtw returns the expected diagonal path for identical sequences."""
    x = [1, 6, 6, 33, 35]
    d, path = dtw(x, list(x), radius=len(x))
    expected = np.array([(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)])
    path = np.array(path)
    return bool(d == 0 and path.shape == expected.shape and (path == expected).all())


def librosa_dtw(
    x: Sequence[float],
    y: Sequence[float],
    radius: int | None = None,
) -> tuple[float, list[tuple[int, int]]]:
    """Exact DTW with absolute difference (the same cost as fastdtw's default)."""
    import librosa

    del radius  # exact DTW needs no search radius

    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    cost = np.abs(xa[:, None] - ya[None, :])
    d, wp = librosa.sequence.dtw(C=cost, backtrack=True)
    return float(d[-1, -1]), [(int(i), int(j)) for i, j in wp[::-1]]


def get_dtw() -> DtwFunc:
    """Return the first working DTW function."""
    from fastdtw import fastdtw as cython_or_default

    if check_dtw(cython_or_default):
        return cython_or_default
    warnings.warn("fastdtw is not working correctly (issue 46)", stacklevel=2)
    try:
        from fastdtw.fastdtw import fastdtw as pure_python

        if check_dtw(pure_python):
            warnings.warn("using the pure Python fastdtw", stacklevel=2)
            return pure_python
    except ImportError:
        pass
    if not check_dtw(librosa_dtw):  # pragma: no cover
        raise RuntimeError("no working DTW implementation")
    warnings.warn("using librosa.sequence.dtw instead of fastdtw", stacklevel=2)
    return librosa_dtw
