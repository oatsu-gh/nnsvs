from pathlib import Path

import numpy as np

from nnsvs.train_util import Dataset


def test_dataset_plain_list_cache(tmp_path: Path) -> None:
    x, y = np.arange(6.0).reshape(3, 2), np.ones((3, 1))
    np.save(tmp_path / "a-feats.npy", x)
    np.save(tmp_path / "b-feats.npy", y)
    ds = Dataset(
        [str(tmp_path / "a-feats.npy")],
        [str(tmp_path / "b-feats.npy")],
        [3],
        allow_cache=True,
        shared_cache=False,
    )
    assert isinstance(ds.caches, list)
    x1, _ = ds[0]
    (tmp_path / "a-feats.npy").unlink()  # 2nd access must come from the cache
    x2, y2 = ds[0]
    assert np.array_equal(x1, x) and np.array_equal(x2, x) and np.array_equal(y2, y)
