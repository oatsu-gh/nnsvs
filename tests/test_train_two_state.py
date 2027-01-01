"""Training of a two-state model with a tiny model, vocoder and data (CPU)"""

from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
import soundfile as sf
import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

from nnsvs.bin import train_two_state

pytest.importorskip("wavehax")

FS, HOP, T = 8000, 40, 200
IN, SIZES = 7, [6, 1, 1, 5]
DIM = sum(SIZES)


def _encoder(in_dim: int, out_dim: int = 8) -> dict[str, Any]:
    return {
        "_target_": "nnsvs.model.FFConvLSTM",
        "in_dim": in_dim,
        "ff_hidden_dim": 16,
        "conv_hidden_dim": 8,
        "lstm_hidden_dim": 4,
        "num_lstm_layers": 1,
        "dropout": 0.0,
        "out_dim": out_dim,
    }


def _diffusion(in_dim: int, out_dim: int) -> dict[str, Any]:
    return {
        "_target_": "nnsvs.diffsinger.GaussianDiffusion",
        "in_dim": in_dim,
        "out_dim": out_dim,
        "encoder": _encoder(in_dim),
        "K_step": 100,
        "denoise_fn": {
            "_target_": "nnsvs.diffsinger.DiffNet",
            "in_dim": out_dim,
            "encoder_hidden_dim": 8,
            "residual_layers": 2,
            "residual_channels": 8,
        },
    }


def _write_acoustic(d: Path) -> None:
    mgc, _, _, bap = SIZES
    net = {
        "_target_": "nnsvs.acoustic_models.NPSSMDNMultistreamParametricModel",
        "in_dim": IN,
        "out_dim": DIM,
        "stream_sizes": SIZES,
        "reduction_factor": 2,
        "mgc_model_bap_conditioning": True,
        "vuv_model_bap_conditioning": False,
        "lf0_model": _encoder(IN, 1),
        "mgc_model": _diffusion(IN + 1 + bap, mgc),
        "bap_model": _diffusion(IN + 1, bap),
        "vuv_model": _encoder(IN + 1, 1),
    }
    config = OmegaConf.create({"stream_sizes": SIZES, "netG": net})
    OmegaConf.save(config, d / "model.yaml")
    torch.save({"state_dict": instantiate(config.netG).state_dict()}, d / "model.pth")


def _write_vocoder(d: Path) -> None:
    (d / "checkpoints").mkdir()
    config = OmegaConf.create(
        {
            "generator": {
                "_target_": "wavehax.generators.SoftVoicingWavehaxGenerator",
                "in_channels": SIZES[0] + SIZES[3] + 1,
                "channels": 2,
                "mult_channels": 1,
                "kernel_size": 3,
                "num_blocks": 1,
                "n_fft": 4 * HOP,
                "hop_length": HOP,
                "sample_rate": FS,
                "prior_type": "pcph_closed_form",
            },
            "discriminator": {
                "_target_": "wavehax.discriminators."
                "MultiResolutionMultiPeriodDiscriminator",
                "periods": [2],
                "period_discriminator_params": {
                    "channels": 2,
                    "kernel_sizes": [5, 3],
                    "downsample_scales": [3, 1],
                    "max_downsample_channels": 4,
                    "use_weight_norm": True,
                    "use_spectral_norm": False,
                },
                "fft_sizes": [64],
                "hop_sizes": [16],
                "win_lengths": [64],
                "spectral_discriminator_params": {
                    "window": "hann_window",
                    "channels": 2,
                    "kernel_sizes": [[3, 3], [3, 3]],
                    "strides": [[2, 1], [1, 1]],
                    "use_weight_norm": True,
                },
            },
        }
    )
    OmegaConf.save(config, d / "config.yaml")
    weights = {k: instantiate(config[k]).state_dict() for k in config}
    torch.save({"model": weights}, d / "checkpoints/checkpoint.pkl")
    np.save(d / "in_vocoder_scaler_mean.npy", np.zeros(DIM))
    np.save(d / "in_vocoder_scaler_scale.npy", np.ones(DIM))


def _write_data(d: Path) -> None:
    rng = np.random.default_rng(0)
    for k in ("in", "out", "wav", "lab"):
        (d / k).mkdir()
    for i in range(3):
        # twice the sampling rate of the vocoder
        wav = 0.1 * rng.standard_normal(2 * T * HOP)
        wav[: T * HOP] *= 0.003  # rest, then a sudden start
        sf.write(d / f"wav/u{i}.wav", wav, 2 * FS)
        half, unit = T * HOP // 2 / FS, 10**7
        (d / f"lab/u{i}.lab").write_text(
            f"0 {int(half * unit)} xx^xx-pau+a=xx\n"
            f"{int(half * unit)} {int(2 * half * unit)} xx^pau-a+xx=xx\n"
        )
        for k, n in (("in", IN), ("out", DIM)):
            np.save(d / k / f"u{i}-feats.npy", rng.random((T, n), np.float32))
    scaler = StandardScaler().fit(rng.standard_normal((9, DIM)))
    scaler.mean_[SIZES[0]], scaler.scale_[SIZES[0]] = np.log(200), 0.1
    joblib.dump(scaler, d / "scaler.joblib")


def test_train(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, write in (
        ("acoustic", _write_acoustic),
        ("vocoder", _write_vocoder),
        ("data", _write_data),
    ):
        (tmp_path / name).mkdir()
        write(tmp_path / name)
    monkeypatch.setattr(train_two_state, "VOCODER_ERROR", np.inf)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # an enabled scaler on the CPU, as with a GPU
    scaler = partial(torch.amp.GradScaler, "cpu", init_scale=4.0)
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *_, **__: scaler())
    data, out = tmp_path / "data", tmp_path / "out"
    with initialize_config_module("nnsvs.bin.conf.train_two_state", version_base=None):
        config = compose(
            "config",
            [
                f"acoustic.model_yaml={tmp_path}/acoustic/model.yaml",
                f"acoustic.checkpoint={tmp_path}/acoustic/model.pth",
                f"vocoder_checkpoint={tmp_path}/vocoder/checkpoints/checkpoint.pkl",
                f"data.in_dir={data}/in",
                f"data.out_dir={data}/out",
                f"data.out_scaler_path={data}/scaler.joblib",
                f"data.wav_dir={data}/wav",
                f"data.label_dir={data}/lab",
                f"out_dir={out}",
                f"log_dir={tmp_path}/log",
                "data.num_workers=0",
                "small_models.edge_model.epochs=1",
                "small_models.silent_model.epochs=1",
                "train.max_steps=12",
                "train.num_segments=2",
                "train.segment_frames=100",
                "train.segments_per_pass=1",
            ],
        )
    config = OmegaConf.create(OmegaConf.to_container(config))
    train_two_state.my_app.__wrapped__(config)

    model = instantiate(OmegaConf.load(out / "model.yaml").netG).eval()
    state = torch.load(out / "latest.pth")["state_dict"]
    model.load_state_dict(state)
    base = torch.load(tmp_path / "acoustic/model.pth")["state_dict"]
    for k, v in base.items():
        if k.startswith(("lf0_model.", "vuv_model.")):
            assert torch.equal(state[k], v)
    # the added inputs are trained, and the output is finite
    added = state["mgc_model.encoder.ff.0.weight"][:, IN + 1 : IN + 4]
    assert added.abs().sum(0).min() > 0
    with torch.no_grad():
        y, _ = model.inference(torch.rand(1, 51, IN), torch.tensor([51]))
    assert y.shape == (1, 51, DIM)
    assert torch.isfinite(y).all()


def test_needs_bap_conditioning() -> None:
    net = {"_target_": "nnsvs.acoustic_models.NPSSMDNMultistreamParametricModel"}
    with pytest.raises(ValueError, match="mgc_model_bap_conditioning"):
        train_two_state.two_state_config(
            OmegaConf.create(), OmegaConf.create({"netG": net})
        )
