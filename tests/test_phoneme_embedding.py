import re
from pathlib import Path

import numpy as np
import pytest
from nnmnkwii.io import hts
from omegaconf import DictConfig, OmegaConf

from nnsvs.logger import getLogger
from nnsvs.phoneme_embedding import (
    check_phoneme_one_hot,
    get_phoneme_one_hot_range,
    resolve_in_ph_indices,
)

ROOT = Path(__file__).parent.parent
HED_DIR = ROOT / "recipes" / "_common" / "hed"
ETK_HED_DIR = ROOT.parent / "enunu_training_kit" / "hed"
DEV_LATEST = str(HED_DIR / "jp_dev_latest.hed")
logger = getLogger(0)


@pytest.mark.parametrize(
    ("hed", "expected"),
    [
        (HED_DIR / "jp_dev_latest.hed", (3, 50)),
        (HED_DIR / "zh_opencpop.hed", (1, 62)),
        (ETK_HED_DIR / "jp_etk_001.hed", (53, 103)),
        (ETK_HED_DIR / "jp_etk_002.hed", (55, 107)),
    ],
)
def test_get_phoneme_one_hot_range(hed: Path, expected: tuple[int, int]) -> None:
    if not hed.exists():
        pytest.skip(f"{hed} not found")
    binary_dict, _ = hts.load_question_set(str(hed), append_hat_for_LL=False)
    start, end, _ = get_phoneme_one_hot_range(binary_dict)
    assert (start, end) == expected


def test_get_phoneme_one_hot_range_not_contiguous() -> None:
    binary_dict, _ = hts.load_question_set(str(HED_DIR / "jp_qst001_nnsvs.hed"))
    with pytest.raises(ValueError, match="連続していません"):
        get_phoneme_one_hot_range(binary_dict)


def test_get_phoneme_one_hot_range_not_found() -> None:
    # 複数音素のグループだけでは current phoneme の one-hot とみなさない
    binary_dict = {
        0: ("C-Phone_Muon", [re.compile(r"\-sil\+"), re.compile(r"\-pau\+")])
    }
    with pytest.raises(ValueError, match="見つかりません"):
        get_phoneme_one_hot_range(binary_dict)


def _model_config(
    start: int | None, end: int | None, embed_dim: int | None = 16
) -> DictConfig:
    sub = {"_target_": "Sub", "embed_dim": embed_dim}
    if start is not None or end is not None:
        sub |= {"in_ph_start_idx": start, "in_ph_end_idx": end}
    return OmegaConf.create({"netG": {"_target_": "Top", "encoder": sub}})


@pytest.mark.parametrize(("start", "end"), [(None, None), (3, None)])
def test_resolve_auto(start: int | None, end: int | None) -> None:
    config = _model_config(start, end)
    OmegaConf.set_struct(config, True)
    assert resolve_in_ph_indices(config, DEV_LATEST, logger) == (3, 50)
    assert config.netG.encoder.in_ph_start_idx == 3
    assert config.netG.encoder.in_ph_end_idx == 50


def test_resolve_match() -> None:
    assert resolve_in_ph_indices(_model_config(3, 50), DEV_LATEST, logger) == (3, 50)


def test_resolve_mismatch() -> None:
    # end を inclusive と誤解した config: 最後の C-Phone が漏れる
    with pytest.raises(ValueError, match=r"漏れる音素: \['C-Phone_"):
        resolve_in_ph_indices(_model_config(3, 49), DEV_LATEST, logger)


def test_resolve_skip() -> None:
    # embed_dim null は検査しない
    assert resolve_in_ph_indices(_model_config(0, 1, None), None, logger) is None
    # 数値記載済みで hed なしは検査を省略 (互換)
    assert resolve_in_ph_indices(_model_config(3, 50), None, logger) is None
    # 自動算出には hed が必要
    with pytest.raises(ValueError, match="question_path"):
        resolve_in_ph_indices(_model_config(None, None), None, logger)


def test_check_phoneme_one_hot(tmp_path: Path) -> None:
    feats = np.zeros((10, 6), dtype=np.float32)
    feats[:, 2] = 1
    feats[:3, 2] = 0  # 3 frames は one-hot が空
    np.save(tmp_path / "a-feats.npy", feats)
    data_config = OmegaConf.create({"train_no_dev": {"in_dir": str(tmp_path)}})
    assert check_phoneme_one_hot(data_config, 1, 4, logger) == pytest.approx(0.3)
    assert check_phoneme_one_hot(data_config, 2, 3, logger) == pytest.approx(0.3)
    feats[:3, 2] = 1
    np.save(tmp_path / "a-feats.npy", feats)
    assert check_phoneme_one_hot(data_config, 1, 4, logger) == 0.0
