import sys
from pathlib import Path

from nnmnkwii.io import hts

sys.path.insert(0, str(Path(__file__).parents[1] / "recipes/_common/no2/utils"))

from util import score_shift_falls_back, shift_score  # ty: ignore[missing-module-member]


def _lab(rows: list[tuple[int, int, str]]) -> hts.HTSLabelFile:
    lab = hts.HTSLabelFile()
    for r in rows:
        lab.append(r)
    return lab


def test_shift_score_uses_audio_offset() -> None:
    # long leading score rest (starts at 0) vs audio starting at 29.69 s
    lab = _lab([(0, 309300000, "pau"), (309300000, 312350000, "sh")])
    out = shift_score(lab, 296900000)
    assert list(out.start_times) == [0, 12400000]
    assert list(out.end_times) == [12400000, 15450000]


def test_shift_score_falls_back_when_first_phoneme_ends_before_audio() -> None:
    lab = _lab([(1319600000, 1320000000, "k"), (1320000000, 1323150000, "w")])
    out = shift_score(lab, 1320000000)
    assert list(out.start_times) == [0, 400000]


def test_score_shift_falls_back() -> None:
    lab = _lab([(1319600000, 1320000000, "k")])
    assert score_shift_falls_back(lab, 1320000000)
    assert not score_shift_falls_back(lab, 1319000000)


def test_offset_corrections_modes() -> None:
    from nnsvs.io.hts import offset_corrections

    offs = [-450000, -400000, -450000, -1000000, 0]
    assert offset_corrections(offs, "segment") == offs
    assert offset_corrections(offs, "none") == [0] * 5
    # median -450000 is kept, only the residual is corrected
    assert offset_corrections(offs, "keep_global_median") == [
        0,
        50000,
        0,
        -550000,
        450000,
    ]
    assert offset_corrections([], "keep_global_median") == []
