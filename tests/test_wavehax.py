import importlib
from pathlib import Path

import numpy as np
import pytest
import pyworld
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from nnsvs.gen import predict_waveform
from nnsvs.util import load_vocoder
from nnsvs.wavehax import WavehaxWrapper

pytest.importorskip("wavehax")

# Small generator size for fast, synthetic-data-only tests.
# There is no official Wavehax checkpoint/recipe for singing voice synthesis,
# so we can only verify the nnsvs-side wiring with a randomly initialized model.
GENERATOR_CFG = {
    "channels": 8,
    "mult_channels": 2,
    "kernel_size": 3,
    "num_blocks": 2,
    "n_fft": 384,
    "hop_length": 240,
    "sample_rate": 48000,
    "prior_type": "pcph_closed_form",
}
SAMPLE_RATE = 48000
HOP_LENGTH = 240
NUM_FRAMES = 10


def _make_acoustic_config(stream_sizes: list[int]) -> DictConfig:
    return OmegaConf.create(
        {
            "stream_sizes": stream_sizes,
            "has_dynamic_features": [False] * len(stream_sizes),
            "num_windows": 1,
        }
    )


def _make_vocoder_config(in_channels: int, feat_names: list[str]) -> DictConfig:
    return OmegaConf.create(
        {
            "generator": {
                "_target_": "wavehax.generators.WavehaxGenerator",
                "in_channels": in_channels,
                **GENERATOR_CFG,
            },
            "discriminator": {},
            "data": {"feat_names": feat_names},
        }
    )


def _save_checkpoint(vocoder_config: DictConfig, path: Path) -> None:
    generator = instantiate(vocoder_config.generator)
    torch.save(
        {"model": {"generator": generator.state_dict()}, "steps": 0, "epochs": 0},
        path,
    )


def _save_dummy_scalers(model_dir: Path, dim: int) -> None:

    np.save(model_dir / "in_vocoder_scaler_mean.npy", np.zeros(dim, dtype=np.float32))
    np.save(model_dir / "in_vocoder_scaler_var.npy", np.ones(dim, dtype=np.float32))
    np.save(model_dir / "in_vocoder_scaler_scale.npy", np.ones(dim, dtype=np.float32))


def test_load_vocoder_and_predict_waveform_melf0(tmp_path: Path) -> None:
    mel_dim = 4
    stream_sizes = [mel_dim, 1, 1]  # mel, lf0, vuv
    acoustic_config = _make_acoustic_config(stream_sizes)

    vocoder_config = _make_vocoder_config(in_channels=mel_dim, feat_names=["mel"])
    model_dir = tmp_path
    OmegaConf.save(vocoder_config, model_dir / "vocoder_model.yaml")
    ckpt_path = model_dir / "checkpoint.pkl"
    _save_checkpoint(vocoder_config, ckpt_path)
    _save_dummy_scalers(model_dir, sum(stream_sizes))

    vocoder, vocoder_in_scaler, loaded_vocoder_config = load_vocoder(
        ckpt_path, "cpu", acoustic_config
    )
    assert isinstance(vocoder, WavehaxWrapper)

    mel = np.random.randn(NUM_FRAMES, mel_dim).astype(np.float32)
    lf0 = np.log(200 * np.ones((NUM_FRAMES, 1), dtype=np.float32))
    vuv = np.ones((NUM_FRAMES, 1), dtype=np.float32)

    wav = predict_waveform(
        "cpu",
        (mel, lf0, vuv),
        vocoder=vocoder,
        vocoder_config=loaded_vocoder_config,
        vocoder_in_scaler=vocoder_in_scaler,
        sample_rate=SAMPLE_RATE,
        feature_type="melf0",
        vocoder_type="wavehax",
    )
    assert wav.shape[0] == NUM_FRAMES * HOP_LENGTH
    assert np.isfinite(wav).all()


def test_load_vocoder_and_predict_waveform_world(tmp_path: Path) -> None:
    mgc_dim = 4
    fftlen = pyworld.get_cheaptrick_fft_size(SAMPLE_RATE)  # ty: ignore[missing-attribute]  # untyped C extension
    ap = 0.4 * np.ones((NUM_FRAMES, fftlen // 2 + 1))
    bap = pyworld.code_aperiodicity(ap, SAMPLE_RATE).astype(np.float32)  # ty: ignore[missing-attribute]  # untyped C extension
    bap_dim = bap.shape[-1]

    stream_sizes = [mgc_dim, 1, 1, bap_dim]  # mgc, lf0, vuv, bap
    acoustic_config = _make_acoustic_config(stream_sizes)

    vocoder_config = _make_vocoder_config(
        in_channels=mgc_dim + bap_dim, feat_names=["mcep", "codeap"]
    )
    model_dir = tmp_path
    OmegaConf.save(vocoder_config, model_dir / "vocoder_model.yaml")
    ckpt_path = model_dir / "checkpoint.pkl"
    _save_checkpoint(vocoder_config, ckpt_path)
    _save_dummy_scalers(model_dir, sum(stream_sizes))

    vocoder, vocoder_in_scaler, loaded_vocoder_config = load_vocoder(
        ckpt_path, "cpu", acoustic_config
    )
    assert isinstance(vocoder, WavehaxWrapper)

    mgc = np.random.randn(NUM_FRAMES, mgc_dim).astype(np.float32)
    lf0 = np.log(200 * np.ones((NUM_FRAMES, 1), dtype=np.float32))
    vuv = np.ones((NUM_FRAMES, 1), dtype=np.float32)

    wav = predict_waveform(
        "cpu",
        (mgc, lf0, vuv, bap),
        vocoder=vocoder,
        vocoder_config=loaded_vocoder_config,
        vocoder_in_scaler=vocoder_in_scaler,
        sample_rate=SAMPLE_RATE,
        feature_type="world",
        vocoder_type="wavehax",
    )
    assert wav.shape[0] == NUM_FRAMES * HOP_LENGTH
    assert np.isfinite(wav).all()


@pytest.mark.parametrize("soft", [True, False])
def test_soft_voicing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, soft: bool
) -> None:
    """The soft V/UV and the F0 of all frames reach the vocoder only if it is soft."""
    stream_sizes = [4, 1, 1, 3]  # hmc, lf0, vuv, src
    name = "SoftVoicingWavehaxGenerator" if soft else "WavehaxGenerator"
    if not hasattr(importlib.import_module("wavehax.generators"), name):
        pytest.skip("needs oatsu-gh/wavehax feat/soft_vuv")
    vocoder_config = _make_vocoder_config(7 + soft, ["hmc", "src"])
    vocoder_config.generator["_target_"] = f"wavehax.generators.{name}"
    OmegaConf.save(vocoder_config, tmp_path / "vocoder_model.yaml")
    _save_checkpoint(vocoder_config, tmp_path / "checkpoint.pkl")
    _save_dummy_scalers(tmp_path, sum(stream_sizes))
    vocoder, scaler, config = load_vocoder(
        tmp_path / "checkpoint.pkl", "cpu", _make_acoustic_config(stream_sizes)
    )
    assert isinstance(vocoder, WavehaxWrapper)
    assert vocoder.soft_voicing == soft

    rng = np.random.default_rng(0)
    hmc, src = (rng.normal(size=(NUM_FRAMES, d)).astype(np.float32) for d in (4, 3))
    lf0 = np.log(np.linspace(200, 300, NUM_FRAMES, dtype=np.float32))[:, None]
    v = np.linspace(-0.1, 1.1, NUM_FRAMES, dtype=np.float32)[:, None]
    seen = {}
    inference = vocoder.inference

    def spy(f0: np.ndarray, aux_feats: torch.Tensor) -> torch.Tensor:
        seen.update(f0=f0, aux=aux_feats.numpy())
        return inference(f0, aux_feats)

    monkeypatch.setattr(vocoder, "inference", spy)
    wav = predict_waveform(
        "cpu",
        (hmc, lf0, v, src),
        vocoder=vocoder,
        vocoder_config=config,
        vocoder_in_scaler=scaler,
        sample_rate=SAMPLE_RATE,
        feature_type="llsm",
        vocoder_type="wavehax",
    )
    assert np.isfinite(wav).all()
    aux = [hmc, src, np.clip(v, 0, 1)] if soft else [hmc, src]
    np.testing.assert_allclose(seen["aux"], np.concatenate(aux, 1))
    f0 = np.exp(lf0) if soft else np.where(v < 0.5, 0, np.exp(lf0))
    np.testing.assert_allclose(seen["f0"], f0)
