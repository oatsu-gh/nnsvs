import numpy as np
import pytest

from nnsvs.two_state import (
    decode_edges,
    edge_features,
    edge_targets,
    fill_gaps,
    find_edges,
    silent_frames,
)

FS = 48000
# rest, k (closure + burst), vowel, closure + burst of t, vowel, rest
PHONES = [
    ("pau", 0.0, 0.5),
    ("a", 0.5, 1.0),
    ("t", 1.0, 1.1),
    ("a", 1.1, 1.6),
    ("pau", 1.6, 2.2),
]


def _voice(fs: int = FS) -> np.ndarray:
    """Silence (-40 dB) 0-0.5 s, sound, closure 1.0-1.08 s, sound with a slow fade-out"""
    t = np.arange(int(2.2 * fs)) / fs
    x = 0.1 * np.random.default_rng(0).standard_normal(len(t))
    gain = np.where(t < 0.5, 0.01, 1.0)
    gain = np.where((t >= 1.0) & (t < 1.08), 0.01, gain)
    fade = np.clip((2.0 - t) / 0.5, 0.01, 1)
    return x * gain * fade


@pytest.mark.parametrize("fs", [48000, 44100])
def test_find_edges(fs: int) -> None:
    edges = find_edges(_voice(fs), fs, PHONES)
    assert edges[:, 1].tolist() == [1, -1, 1]  # the fade-out is not an edge
    assert np.abs(edges[:, 0] - [100, 200, 216]).max() <= 1


def test_find_edges_without_sudden_change() -> None:
    x = 0.1 * np.random.default_rng(0).standard_normal(int(2.2 * FS))
    assert find_edges(x, FS, PHONES).shape == (0, 2)


def test_silent_frames() -> None:
    x = _voice()
    edges = find_edges(x, FS, PHONES)
    silent = silent_frames(x, FS, edges)
    assert len(silent) == 440
    expected = np.zeros(440, bool)
    expected[:100] = expected[200:216] = True
    assert (silent != expected).sum() <= 3
    # a loud "closure" (the edge is there, but it is not quiet) is not silent
    assert not silent_frames(x, FS, np.array([[300, 1]])).any()


def test_frame_period() -> None:
    edges = find_edges(_voice(), FS, PHONES, frame_period=10)
    assert np.abs(edges[:, 0] - [50, 100, 108]).max() <= 1
    with pytest.raises(ValueError):
        find_edges(_voice(), FS, PHONES, frame_period=0.3)


def test_edge_features() -> None:
    silent = np.zeros(50, bool)
    silent[:20] = True
    f = edge_features(silent, np.array([[20, 1]]), width=4)
    assert f.shape == (50, 3)
    np.testing.assert_allclose(f[16:24, 0], (np.arange(-4, 4) + 0.5) / 4)
    assert (f[16:24, 1] == 1).all()
    assert not f[:16, :2].any() and not f[24:, :2].any()
    np.testing.assert_array_equal(f[:, 2], silent)
    assert not edge_features(silent, np.zeros((0, 2), int))[:, :2].any()


def test_fill_gaps() -> None:
    y = np.arange(10.0)[:, None] ** 2
    keep = np.ones(10, bool)
    keep[[0, 4, 5, 9]] = False
    out = fill_gaps(y, keep)
    np.testing.assert_allclose(out[:, 0], [1, 1, 4, 9, 18, 27, 36, 49, 64, 64])
    assert y[4, 0] == 16  # the input is kept
    assert fill_gaps(y, np.zeros(10, bool)) is y


def test_decode_edges_recovers_targets() -> None:
    silent = np.zeros(60, bool)
    silent[:20] = silent[40:50] = True
    edges = np.array([[20, 1], [40, -1], [50, 1]])
    q, e = decode_edges(edge_targets(silent, edges))
    np.testing.assert_array_equal(q, silent)
    np.testing.assert_array_equal(e, edges)
    # an improbable edge is dropped, and the silence is kept
    p = edge_targets(silent, edges[:1])
    q, e = decode_edges(p)
    np.testing.assert_array_equal(q, silent)
    np.testing.assert_array_equal(e, edges[:1])
