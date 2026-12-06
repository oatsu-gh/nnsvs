from pathlib import Path

import numpy as np
from nnmnkwii.io import hts

from nnsvs.nucleus_timing import (
    ROLE_C,
    ROLE_N,
    ROLE_T,
    extract_targets,
    get_roles,
    nucleus_timing_features,
    reconstruct_start_times,
    shrink_to_score,
)

F = 50000  # 5 ms in 100 ns
# notes: (score start [frames], [(kind, phoneme, GT start [frames])])
NOTES = [
    (0, [("p", "pau", 0)]),
    (100, [("c", "k", 88), ("v", "a", 104)]),  # cv, late vowel
    (160, [("v", "a", 155), ("b", "br", 180)]),  # vb, early vowel
    (200, [("c", "s", 185), ("v", "a", 199), ("v", "i", 230)]),  # cvv
    (260, [("c", "k", 250), ("v", "a", 262), ("c", "t", 280), ("v", "o", 284)]),
    (300, [("c", "cl", 290), ("c", "t", 295), ("v", "e", 301)]),  # two C
    (340, [("p", "pau", 352)]),  # rest, late release
]
END = 400


def _labels(gt: bool) -> hts.HTSLabelFile:
    rows = [(s, k, p, g) for s, ph in NOTES for k, p, g in ph]
    starts = [(g if gt else s) * F for s, _, _, g in rows]
    ends = [*starts[1:], END * F]
    lab = hts.HTSLabelFile()
    for (_, k, p, _), a, b in zip(rows, starts, ends, strict=True):
        lab.append((a, b, f"{k}@xx^xx-{p}+xx"), strict=False)
    return lab


def test_roles() -> None:
    note_indices, roles = get_roles(_labels(gt=False))
    assert note_indices == [0, 1, 3, 5, 8, 12, 15]
    expected = "N CN NT CNT CNTT CCN N".replace(" ", "")
    code = {"C": ROLE_C, "N": ROLE_N, "T": ROLE_T}
    assert list(roles) == [code[c] for c in expected]


def test_round_trip() -> None:
    score, gt = _labels(gt=False), _labels(gt=True)
    s, g = np.asarray(score.start_times), np.asarray(gt.start_times)
    note_indices, roles = get_roles(score)
    y = extract_targets(s, g, END * F, note_indices, roles, log_consonant=False)
    assert y[2] == 20.0  # N offset [ms]
    assert y[1] == 80.0  # C duration [ms]
    rec = reconstruct_start_times(s, END * F, note_indices, roles, y)
    np.testing.assert_array_equal(rec, g)
    y_log = extract_targets(s, g, END * F, note_indices, roles)  # C: log ms
    np.testing.assert_allclose(np.exp(y_log[roles == ROLE_C]), y[roles == ROLE_C])
    np.testing.assert_array_equal(y_log[roles != ROLE_C], y[roles != ROLE_C])


def test_constraints() -> None:
    score = _labels(gt=False)
    s = np.asarray(score.start_times)
    note_indices, roles = get_roles(score)
    rng = np.random.default_rng(0)
    y = rng.normal(0, 500, len(roles))  # absurd predictions
    rec = reconstruct_start_times(s, END * F, note_indices, roles, y)
    assert rec[0] == 0
    assert np.all(np.diff(np.append(rec, END * F)) >= F)
    assert np.all(rec % F == 0)

    # consonant clip: 200 ms consonant before a note following a 300 ms note
    y = np.zeros(len(roles))
    y[roles == ROLE_C] = 200.0
    y[roles == ROLE_T] = 0.1
    rec = reconstruct_start_times(
        s, END * F, note_indices, roles, y, max_consonant_ratio=0.5
    )
    # "s" of the cvv note (index 5) follows the 200 ms vb note (index 3)
    assert s[5] - rec[5] == 0.5 * (s[5] - s[3])


def test_shrink_to_score() -> None:
    mu, sigma = np.array([40.0, 40.0, 40.0]), np.array([0.0, 20.0, 1e6])
    np.testing.assert_array_equal(shrink_to_score(mu, sigma, None), mu)
    np.testing.assert_array_equal(shrink_to_score(mu, sigma, np.inf), mu)
    out = shrink_to_score(mu, sigma, 20.0)
    assert out[0] == 40.0 and out[1] == 20.0 and abs(out[2]) < 1e-6


def test_features() -> None:
    d = Path(__file__).parent / "data"
    labels = hts.load(str(d / "nitech_jp_song070_f001_004.lab"))
    binary_dict, numeric_dict = hts.load_question_set(str(d / "jp_test.hed"))
    x = nucleus_timing_features(labels, binary_dict, numeric_dict)
    assert x.shape == (len(labels), len(binary_dict) + len(numeric_dict) + 5)
    np.testing.assert_array_equal(x[:, -5:-2].sum(1), 1)
