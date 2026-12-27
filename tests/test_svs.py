import json
import logging
import shutil
from pathlib import Path

import joblib
import numpy as np
import pysinsy
import pytest
import torch
from hydra.utils import instantiate
from nnmnkwii.io import hts
from omegaconf import OmegaConf
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from nnsvs.io.hts import full_to_mono
from nnsvs.pretrained import retrieve_pretrained_model
from nnsvs.svs import NEUTRINO, SPSVS
from nnsvs.util import example_xml_file


@pytest.mark.parametrize("post_filter_type", ["merlin", "gv", "nnsvs", "none"])
@pytest.mark.parametrize("vocoder_type", ["world"])
def test_svs(post_filter_type: str, vocoder_type: str) -> None:
    model_dir = retrieve_pretrained_model("r9y9/yoko_latest")
    engine = SPSVS(model_dir, verbose=100)

    contexts = pysinsy.extract_fullcontext(example_xml_file(key="get_over"))
    labels = hts.HTSLabelFile.create_from_contexts(contexts)

    wav, sr = engine.svs(
        labels,
        post_filter_type=post_filter_type,
        vocoder_type=vocoder_type,
    )
    assert sr == 48000
    assert np.isfinite(wav).all()


def test_svs_options() -> None:
    model_dir = retrieve_pretrained_model("r9y9/yoko_latest")
    engine = SPSVS(model_dir, verbose=100)

    contexts = pysinsy.extract_fullcontext(example_xml_file(key="get_over"))
    labels = hts.HTSLabelFile.create_from_contexts(contexts)

    engine.svs(
        labels,
        fill_silence_to_rest=True,
    )
    engine.svs(
        labels,
        force_fix_vuv=True,
    )


def test_segmented_svs() -> None:
    model_dir = retrieve_pretrained_model("r9y9/yoko_latest")
    engine = SPSVS(model_dir, verbose=100)

    contexts = pysinsy.extract_fullcontext(example_xml_file(key="get_over"))
    labels = hts.HTSLabelFile.create_from_contexts(contexts)

    wav, sr = engine.svs(
        labels,
        segmented_synthesis=True,
    )
    assert sr == 48000
    assert np.isfinite(wav).all()


def test_neutrino() -> None:
    model_dir = retrieve_pretrained_model("r9y9/yoko_latest")
    engine = NEUTRINO(model_dir, verbose=100)

    musicxml = example_xml_file(key="get_over")
    full_labels, mono_labels = engine.musicxml2label(musicxml)

    assert len(full_labels) == len(mono_labels)

    num_phrases = engine.get_num_phrases(mono_labels)
    assert num_phrases >= 1

    timing_labels = full_to_mono(engine.predict_timing(full_labels))
    f0, mgc, bap = engine.predict_acoustic(full_labels, timing_labels)
    assert len(f0) == len(mgc) == len(bap)

    wav = engine.predict_waveform(f0, mgc, bap, vocoder_type="world")
    assert np.isfinite(wav).all()

    wav, sr = engine.svs(full_labels)
    assert np.isfinite(wav).all()
    assert sr == 48000


def test_neutrino_phrase() -> None:
    model_dir = retrieve_pretrained_model("r9y9/yoko_latest")
    engine = NEUTRINO(model_dir, verbose=100)

    musicxml = example_xml_file(key="get_over")
    full_labels, mono_labels = engine.musicxml2label(musicxml)
    num_phrases = engine.get_num_phrases(mono_labels)
    assert num_phrases >= 1

    timing_labels = full_to_mono(engine.predict_timing(full_labels))

    phraselist = engine.get_phraselist(full_labels, timing_labels)
    print(phraselist)

    f0, mgc, bap = engine.predict_acoustic(full_labels, timing_labels, phrase_num=1)
    assert len(f0) == len(mgc) == len(bap)

    wav = engine.predict_waveform(f0, mgc, bap, vocoder_type="world")
    assert np.isfinite(wav).all()


def _pack_nucleus_timing(model_dir: Path, tmp_path: Path) -> Path:
    """Copy a packed model and add a random nucleus timing model to it."""
    dst = tmp_path / "packed"
    shutil.copytree(model_dir, dst)
    binary_dict, numeric_dict = hts.load_question_set(dst / "qst.hed")
    in_dim = len(binary_dict) + len(numeric_dict) + 5
    nt = dst / "nucleus_timing"
    nt.mkdir()
    conf = OmegaConf.create(
        {
            "netG": {
                "_target_": "nnsvs.model.VariancePredictor",
                "in_dim": in_dim,
                "out_dim": 2,
                "hidden_dim": 16,
                "num_layers": 2,
                "kernel_size": 3,
                "use_mdn": False,
            }
        }
    )
    OmegaConf.save(conf, nt / "model.yaml")
    torch.manual_seed(0)
    model = instantiate(conf.netG)
    torch.save({"state_dict": model.state_dict()}, nt / "model.pth")
    rng = np.random.default_rng(0)
    joblib.dump(
        MinMaxScaler().fit(rng.random((10, in_dim))),
        nt / "in_nucleus_timing_scaler.joblib",
    )
    joblib.dump(
        StandardScaler().fit(rng.random((10, 2))[:, :1]),
        nt / "out_nucleus_timing_scaler.joblib",
    )
    stats = {
        "mean": [100.0, 0.0, 0.0],
        "std": [50.0, 30.0, 30.0],
        "log_consonant": False,
        "consonant_ratio_p95": 0.5,
    }
    (nt / "out_nucleus_timing_role_stats.json").write_text(json.dumps(stats))
    with (dst / "config.yaml").open("a") as f:
        f.write(
            "nucleus_timing:\n    dir: nucleus_timing\n    checkpoint: model.pth\n    tau: 20\n"
        )
    return dst


def test_svs_nucleus_timing(tmp_path: Path) -> None:
    model_dir = retrieve_pretrained_model("r9y9/yoko_latest")
    packed = _pack_nucleus_timing(model_dir, tmp_path)
    contexts = pysinsy.extract_fullcontext(example_xml_file(key="get_over"))
    labels = hts.HTSLabelFile.create_from_contexts(contexts)

    # existing packed model (no nucleus_timing) keeps timelag + duration
    assert SPSVS(model_dir).timing_model == "timelag_duration"

    # config.yaml has nucleus_timing: used by default
    engine = SPSVS(packed)
    assert engine.timing_model == "nucleus"
    modified = engine.predict_timing(labels)
    assert len(modified) == len(labels)
    assert modified.start_times[0] == 0
    assert modified.end_times[:-1] == modified.start_times[1:]
    wav, sr = engine.svs(labels, post_filter_type="none")
    assert sr == 48000
    assert np.isfinite(wav).all()

    # switch back by argument
    engine = SPSVS(packed, timing_model="timelag_duration")
    assert engine.timing_model == "timelag_duration"
    engine.predict_timing(labels)

    # explicit nucleus without the model
    with pytest.raises(FileNotFoundError):
        SPSVS(model_dir, timing_model="nucleus")


@pytest.mark.parametrize(
    ("key", "arg", "cfg", "expected"),
    [
        ("src_smoothing_cutoff", None, None, None),
        ("src_smoothing_cutoff", None, 10, 10),
        ("src_smoothing_cutoff", 5, 10, 5),
        ("src_smoothing_cutoff", 0, 10, None),
        ("src_smoothing_cutoff", -1, 10, None),
        ("post_filter_type", None, None, "gv"),
        ("post_filter_type", None, "none", "none"),
        ("post_filter_type", "gv", "none", "gv"),
    ],
)
def test_spsvs_postprocess_default(
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    arg: float | str | None,
    cfg: float | str | None,
    expected: float | str | None,
) -> None:
    from nnsvs import svs as svs_mod

    seen = {}

    def fake(**kwargs: object) -> tuple:
        seen.update(kwargs)
        return ()

    monkeypatch.setattr(svs_mod, "postprocess_acoustic", fake)
    engine = SPSVS.__new__(SPSVS)
    engine.logger = logging.getLogger("test")
    conf: dict[str, object] = {
        "frame_period": 5,
        "acoustic": {"relative_f0": False},
    }
    if cfg is not None:
        conf[key] = cfg
    engine.config = OmegaConf.create(conf)
    for name in [
        "device",
        "binary_dict",
        "numeric_dict",
        "acoustic_config",
        "acoustic_out_static_scaler",
        "postfilter_model",
        "postfilter_config",
        "postfilter_out_scaler",
        "sample_rate",
        "feature_type",
        "vocoder",
    ]:
        setattr(engine, name, None)
    engine.postprocess_acoustic(None, None, **{key: arg})  # ty: ignore[invalid-argument-type]
    assert seen[key] == expected
    assert seen["vuv_threshold"] == 0.5
