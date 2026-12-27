from concurrent.futures import ThreadPoolExecutor
from time import sleep

import numpy as np
import pytest
from scipy.signal import resample_poly

pytest.importorskip("pyllsm2")

from nnsvs import llsm, soft_vuv

FS = 48000
HOP = 240
N = 200  # frames


def tone(f0: float = 220.0, seconds: float = N * HOP / FS) -> np.ndarray:
    """Harmonics with a -6 dB/oct slope."""
    t = np.arange(int(FS * seconds)) / FS
    return np.sum([0.1 / k * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 40)], 0)


def noise() -> np.ndarray:
    """White noise without the low band."""
    x = np.random.default_rng(0).standard_normal(N * HOP) * 0.05
    return np.diff(np.diff(x, prepend=0), prepend=0)


def test_periodicity_separates_tone_and_noise() -> None:
    f0 = np.full(N, 220.0)
    for x, check in ((tone(), lambda r: r.min() > 0.95), (noise(), None)):
        r = soft_vuv.periodicity(soft_vuv.normalize_band(resample_poly(x, 1, 3)), f0)[
            5:-5
        ]
        assert check(r) if check else np.median(r) < 0.6
    assert (soft_vuv.periodicity(np.zeros(N * 80), np.zeros(N)) == 0).all()


def test_fuse_f0_avoids_subharmonics_and_dropouts() -> None:
    good, bad = np.full(N, 220.0), np.full(N, 220.0)
    bad[50:80] = 110.0  # subharmonic
    good[120:140] = 0.0  # dropout
    f0, r = soft_vuv.fuse_f0(resample_poly(tone(), 1, 3), np.stack([good, bad]))
    np.testing.assert_allclose(f0, 220.0)
    assert r[5:-5].min() > 0.95


def test_fuse_f0_without_candidates() -> None:
    f0, r = soft_vuv.fuse_f0(np.zeros(N * 80), np.zeros((2, N)))
    assert (f0 == 0).all()
    assert (r == 0).all()


def test_voicing_uses_the_low_band() -> None:
    aperiodic = np.zeros(N)
    assert soft_vuv.voicing(tone(), aperiodic, FS)[5:-5].min() == 1
    assert soft_vuv.voicing(noise(), aperiodic, FS)[5:-5].max() == 0
    assert soft_vuv.voicing(noise(), np.ones(N), FS).min() == 1


def test_extract() -> None:
    x = np.r_[noise(), tone()]
    y = resample_poly(x, 1, 3)
    feats = soft_vuv.extract(x, y, np.full(2 * N, 220.0), FS)
    assert feats.shape == (2 * N, sum(llsm.stream_sizes(psdres_stats=True)))
    assert np.isfinite(feats).all()
    lf0, v = feats[:, 60], feats[:, 61]
    np.testing.assert_allclose(np.exp(lf0[N + 10 : -10]), 220.0, rtol=0.01)
    assert (v[10 : N - 10] < 0.5).mean() > 0.9
    assert v[N + 10 : -10].min() == 1


def test_fcpe_f0_upsamples_and_keeps_dropouts() -> None:
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Linear):
        def infer(self, wav: object, **_: object) -> object:
            return torch.tensor([100.0, 400.0, 0.0])[None, :, None]

    f0 = soft_vuv.fcpe_f0(Model(1, 1), np.zeros(6 * soft_vuv.HOP_F0))
    np.testing.assert_allclose(f0, [100, 200, 400, 0, 0, 0])


@pytest.mark.parametrize("before", [True, False])
def test_fcpe_f0_disables_tf32_in_threads(
    before: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    cudnn = torch.backends.cudnn
    monkeypatch.setattr(cudnn, "allow_tf32", before)
    running = []  # calls inside infer
    seen = []  # (number of running calls, flag) during infer

    class Model(torch.nn.Linear):
        def infer(self, wav: object, **_: object) -> object:
            running.append(self)
            sleep(0.01)
            seen.append((len(running), cudnn.allow_tf32))
            running.remove(self)
            if len(seen) == 4:
                raise RuntimeError
            return torch.full((1, 3, 1), 100.0)

    def run(model: Model) -> None:
        soft_vuv.fcpe_f0(model, np.zeros(6 * soft_vuv.HOP_F0))

    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(run, Model(1, 1)) for _ in range(8)]
    assert sum(job.exception() is not None for job in jobs) == 1
    assert seen == [(1, False)] * 8
    assert cudnn.allow_tf32 is before  # restored after an error too
