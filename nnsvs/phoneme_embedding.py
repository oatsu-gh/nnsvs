"""Phoneme embedding の入力区間 (in_ph_start_idx / in_ph_end_idx) を hed から求める

phoneme embedding (``embed_dim`` 非 null) を使う model は、入力特徴量のうち
current phoneme の one-hot 区間 ``[in_ph_start_idx, in_ph_end_idx)`` を
embedding に置き換える。end は排他的 (最後の C-Phone の index + 1)。
"""

import logging
from glob import glob
from os.path import join

import joblib
import numpy as np
from hydra.utils import to_absolute_path
from nnmnkwii.io import hts
from omegaconf import DictConfig, ListConfig, open_dict

_KEYS = ("in_ph_start_idx", "in_ph_end_idx")


def get_phoneme_one_hot_range(binary_dict: dict) -> tuple[int, int, list[str]]:
    """current phoneme の one-hot 群の区間を求める

    名前が ``C-Phone_`` で始まり、パターンが単一音素 (``*-X+*`` 1 個) の
    binary QS の連続区間を返す。

    Args:
        binary_dict (dict): ``nnmnkwii.io.hts.load_question_set`` の binary dict

    Returns:
        tuple: (start, end (排他的), 全 binary QS の名前)

    Raises:
        ValueError: 該当する QS が無い、または連続していない場合
    """
    names = [name for name, _ in binary_dict.values()]
    idx = [
        i
        for i, (name, regexes) in enumerate(binary_dict.values())
        if name.startswith("C-Phone_")
        and len(regexes) == 1
        and regexes[0].pattern.startswith(r"\-")
        and regexes[0].pattern.endswith(r"\+")
    ]
    if not idx:
        raise ValueError(
            "hed に current phoneme の one-hot QS "
            "(名前が C-Phone_ で始まり、パターンが {*-X+*} 1 個) が見つかりません"
        )
    start, end = idx[0], idx[-1] + 1
    if idx != list(range(start, end)):
        gaps = [names[i] for i in range(start, end) if i not in idx]
        raise ValueError(
            f"hed の current phoneme の one-hot QS が連続していません "
            f"(区間 {start}..{end - 1} に他の QS が混在: {gaps})"
        )
    return start, end, names


def _embedding_nodes(node: object) -> list[DictConfig]:
    """phoneme embedding を使う model の config node (embed_dim 非 null) を集める"""
    found = []
    if isinstance(node, DictConfig):
        if "_target_" in node and node.get("embed_dim") is not None:
            found.append(node)
        for v in node.values():
            found += _embedding_nodes(v)
    elif isinstance(node, ListConfig):
        for v in node:
            found += _embedding_nodes(v)
    return found


def resolve_in_ph_indices(
    model_config: DictConfig, question_path: str | None, logger: logging.Logger
) -> tuple[int, int] | None:
    """学習時に in_ph_start_idx / in_ph_end_idx を hed と照合・自動設定する

    - 未記載または null: hed から算出した値を config に埋め込む
    - 数値が記載済みで一致: info ログのみ
    - 数値が記載済みで不一致: ValueError

    Args:
        model_config (DictConfig): model の config (``config.model``)。in-place で更新する
        question_path (str | None): hed の path
        logger (logging.Logger): logger

    Returns:
        tuple | None: hed から算出した (start, end)。検査しなかった場合は None
    """
    nodes = _embedding_nodes(model_config)
    if not nodes:
        return None
    if not question_path:
        if any(n.get(k) is None for n in nodes for k in _KEYS):
            raise ValueError(
                "in_ph_start_idx / in_ph_end_idx を hed から自動算出するには "
                "data.question_path を指定してください"
            )
        logger.info("data.question_path が未指定のため in_ph_*_idx の検査を省略します")
        return None

    binary_dict, _ = hts.load_question_set(
        to_absolute_path(question_path), append_hat_for_LL=False
    )
    start, end, names = get_phoneme_one_hot_range(binary_dict)
    for node in nodes:
        target = node["_target_"]
        cfg_start, cfg_end = node.get(_KEYS[0]), node.get(_KEYS[1])
        if cfg_start is None or cfg_end is None:
            with open_dict(node):
                node[_KEYS[0]], node[_KEYS[1]] = start, end
            logger.info(f"{target}: in_ph_start_idx={start}, in_ph_end_idx={end} (hed)")
            continue
        if (cfg_start, cfg_end) == (start, end):
            logger.info(f"{target}: in_ph_start_idx / in_ph_end_idx は hed と一致")
            continue
        cfg = set(range(cfg_start, cfg_end))
        hed = set(range(start, end))
        missing = [names[i] for i in sorted(hed - cfg)]
        extra = [names[i] if i < len(names) else str(i) for i in sorted(cfg - hed)]
        raise ValueError(
            f"{target}: in_ph_start_idx / in_ph_end_idx が hed ({question_path}) "
            f"と一致しません。config: {cfg_start}, {cfg_end} / "
            f"hed からの算出値: {start}, {end} (end は最後の C-Phone の index + 1)。"
            f"漏れる音素: {missing}、余分な QS: {extra}。"
            "config の in_ph_start_idx / in_ph_end_idx を null (自動) にするか、"
            "hed の内容を見直してください"
        )
    return start, end


def check_phoneme_one_hot(
    data_config: DictConfig,
    start: int,
    end: int,
    logger: logging.Logger,
    max_files: int = 10,
) -> float | None:
    """学習データの one-hot 区間の和がちょうど 1 でない frame の割合を検査する

    先頭 ``max_files`` 個の入力特徴量だけを見る (コスト削減のため)。

    Returns:
        float | None: 和が 1 でない frame の割合。検査できなかった場合は None
    """
    in_dir = data_config.get("train_no_dev", {}).get("in_dir")
    if not isinstance(in_dir, str):
        return None
    files = sorted(glob(join(to_absolute_path(in_dir), "*-feats.npy")))[:max_files]
    if not files:
        return None
    feats = np.concatenate([np.load(f) for f in files])[:, start:end]
    scaler_path = data_config.get("in_scaler_path")
    if scaler_path:
        scaler = joblib.load(to_absolute_path(scaler_path))
        feats = (feats - scaler.min_[start:end]) / scaler.scale_[start:end]
    ratio = float(np.mean(np.abs(feats.sum(axis=1) - 1) > 1e-3))
    if ratio > 0:
        logger.warning(
            f"phoneme one-hot 区間 [{start}, {end}) の和が 1 でない frame が "
            f"{ratio:.1%} あります (先頭 {len(files)} files)。"
            "hed の C-Phone QS に漏れや重複がないか確認してください"
        )
    else:
        logger.info(f"phoneme one-hot 区間 [{start}, {end}) は全 frame で和が 1")
    return ratio
