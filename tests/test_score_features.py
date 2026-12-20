from pathlib import Path

import numpy as np
import pytest
from nnmnkwii.io import hts
from omegaconf import OmegaConf

from nnsvs.data import MusicalLinguisticSource
from nnsvs.score_features import (
    SCORE_FEATURES,
    append_score_features,
    check_input_dim,
    load_sidecar,
    resolve,
    save_sidecar,
    score_features,
    sync_model_config,
)

F = 50000  # 5 ms in 100 ns
DATA = Path(__file__).parent / "data"
# notes: (score start [frames], [(phoneme, GT start [frames])])
NOTES = [
    (0, [("pau", 0)]),
    (100, [("k", 88), ("a", 104)]),
    (160, [("a", 155)]),
    (200, [("pau", 205)]),
    (240, [("s", 230), ("a", 244)]),
]
END = 300


def _labels(gt: bool) -> hts.HTSLabelFile:
    rows = [(s, p, g) for s, ph in NOTES for p, g in ph]
    lab = hts.HTSLabelFile()
    if gt:
        starts = [g * F for _, _, g in rows]
        ends = [*starts[1:], END * F]
    else:  # score labels: every phoneme of a note has the note start/end
        onsets = [s for s, _ in NOTES]
        bounds = dict(zip(onsets, [*onsets[1:], END], strict=True))
        starts = [s * F for s, _, _ in rows]
        ends = [bounds[s] * F for s, _, _ in rows]
    for (_, p, _), a, b in zip(rows, starts, ends, strict=True):
        lab.append((a, b, f"xx@xx^xx-{p}+xx"), strict=False)
    return lab


def test_resolve() -> None:
    assert resolve(None) == [] and resolve("") == []
    assert resolve("note_v1") == list(SCORE_FEATURES)
    assert resolve("log_len, phrase_pos") == ["log_len", "phrase_pos"]
    assert resolve(OmegaConf.create(["log_len"])) == ["log_len"]
    with pytest.raises(ValueError):
        resolve("foo")


def test_note_features() -> None:
    f = score_features(_labels(gt=False), list(SCORE_FEATURES))
    assert f.shape == (7, 5)
    # note lengths [s]: pau 0.5, ka 0.3, a 0.2, pau 0.2, sa 0.3
    np.testing.assert_allclose(np.exp(f[:, 0]), [0.5, 0.3, 0.3, 0.2, 0.2, 0.3, 0.3])
    np.testing.assert_allclose(f[0, 1], 0.0)  # no previous note
    np.testing.assert_allclose(np.exp(f[1, 1]), 0.5)
    np.testing.assert_allclose(np.exp(f[3, 2]), 0.2)
    # phrases: [ka, a] (0.5-1.0 s), [sa] (1.2-1.5 s); rests are 0
    np.testing.assert_allclose(f[:, 3], [0, 0, 0, 0.3, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(f[:, 4], [0, 0.5, 0.5, 0.2, 0, 0.3, 0.3], atol=1e-6)


def test_frame_features() -> None:
    score, gt = _labels(gt=False), _labels(gt=True)
    f = score_features(score, ["log_len"], gt, F)
    assert len(f) == END
    # frames follow the GT (aligned) durations, values the score notes
    np.testing.assert_allclose(np.exp(f[87:89, 0]), [0.5, 0.3])
    with pytest.raises(ValueError):
        score_features(score, ["log_len"], gt[:3], F)


def test_append() -> None:
    x = np.zeros((7, 3), dtype=np.float32)
    assert append_score_features(x, [], _labels(gt=False)) is x
    y = append_score_features(x, ["log_len", "phrase_pos"], _labels(gt=False))
    assert y.shape == (7, 5) and y.dtype == np.float32


def test_sidecar_and_sync(tmp_path: Path) -> None:
    save_sidecar(tmp_path, [])
    assert load_sidecar(tmp_path) == []
    cfg = OmegaConf.create({"netG": {}})
    assert sync_model_config(cfg, tmp_path) == []
    assert "score_features" not in cfg  # off: model.yaml unchanged

    save_sidecar(tmp_path, ["log_len"])
    assert sync_model_config(cfg, tmp_path) == ["log_len"]
    assert list(cfg.score_features) == ["log_len"]
    with pytest.raises(ValueError):
        sync_model_config(OmegaConf.create({"score_features": "note_v1"}), tmp_path)
    save_sidecar(tmp_path, [])  # disabled: stale sidecar is removed
    assert load_sidecar(tmp_path) == []


def test_check_input_dim() -> None:
    class Scaler:
        scale_ = np.ones(4)

    check_input_dim(np.zeros((2, 4)), Scaler(), [])
    with pytest.raises(ValueError):
        check_input_dim(np.zeros((2, 5)), Scaler(), ["log_len"])


@pytest.mark.parametrize("frame", [False, True])
def test_data_source(frame: bool) -> None:
    def source(**kw: object) -> MusicalLinguisticSource:
        return MusicalLinguisticSource(
            DATA / "utt_list.txt",
            DATA / "label_phone_align",
            DATA / "jp_test.hed",
            add_frame_features=frame,
            subphone_features="coarse_coding" if frame else None,
            **kw,  # ty: ignore[invalid-argument-type]  # only score_* keywords
        )

    base = source()
    ext = source(score_features="note_v1", score_label_root=DATA / "label_phone_align")
    path = base.collect_files()[0]
    x0, x1 = base.collect_features(path), ext.collect_features(path)
    assert x1.shape == (len(x0), x0.shape[1] + len(SCORE_FEATURES))
    np.testing.assert_array_equal(x1[:, : x0.shape[1]], x0)
