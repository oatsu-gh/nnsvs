import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from nnmnkwii.io import hts

sys.path.insert(0, str(Path(__file__).parents[1] / "recipes/_common/no2/utils"))

from util import score_shift_falls_back, shift_score

RECIPES = Path(__file__).parents[1] / "recipes"
NO2_UTILS = RECIPES / "_common/no2/utils"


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


# finalize_lab.py is the only reader of global_offset_correction
NO2_CONFIGS = [
    p
    for p in sorted(RECIPES.glob("*/*/*config.yaml"))
    if "global_offset_correction:" in p.read_text(encoding="utf-8")
]


@pytest.mark.parametrize(
    "path", NO2_CONFIGS, ids=lambda p: str(p.relative_to(RECIPES).parent)
)
def test_no2_recipes_set_offset_correction_mode(path: Path) -> None:
    from nnsvs.io.hts import OFFSET_CORRECTION_MODES

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["offset_correction_mode"] in OFFSET_CORRECTION_MODES


def test_finalize_lab_rejects_unknown_offset_correction_mode(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        f"out_dir: {tmp_path.as_posix()}\noffset_correction_mode: median\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [sys.executable, str(NO2_UTILS / "finalize_lab.py"), str(config)],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "Unknown offset_correction_mode: median" in res.stderr
