"""Make a two-state acoustic model from a trained acoustic model.

1. Measure the edges of the voice (sudden starts and stops) in the recordings
2. Train the edge predictor and the model of the silent frames, from scratch
3. Fine-tune the MGC and BAP diffusion models on the sounding frames, with losses on the
   waveform of the vocoder

Saves ``model.yaml`` and ``latest.pth`` of a
:class:`nnsvs.acoustic_models.TwoStateParametricModel`.
"""

import logging
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import hydra
import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from hydra.utils import instantiate, to_absolute_path
from nnmnkwii.io import hts
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter

from nnsvs.acoustic_models import TwoStateParametricModel
from nnsvs.acoustic_models.two_state import NUM_EDGE_FEATURES
from nnsvs.diffsinger import GaussianDiffusion, GroupedDiffusion
from nnsvs.logger import getLogger
from nnsvs.optimizers import RAdamScheduleFree
from nnsvs.train_util import recalibrate_batch_norm
from nnsvs.two_state import (
    edge_features,
    edge_targets,
    fill_gaps,
    find_edges,
    silent_frames,
)
from nnsvs.util import init_seed
from nnsvs.wave_loss import FixedVocoder, WaveLoss, find_vocoder_dir, spectral_distance

NUM_LEVELS = 4  # of the noise, for the scaling of the gradients
VOCODER_ERROR = 8.0  # [dB]. About 5 if the features are right, 20 if not normalized


@dataclass
class Utterance:
    """Normalized features and the measured state of an utterance (T, ...)"""

    name: str
    x: np.ndarray  # input features
    y: np.ndarray  # MGC and BAP
    lf0: np.ndarray
    vuv: np.ndarray
    edges: np.ndarray  # input features of the edges
    edge_targets: np.ndarray


Batch = dict[str, torch.Tensor]


def two_state_config(config: DictConfig, acoustic: DictConfig) -> DictConfig:
    """Model config of the two-state model made from that of the acoustic model"""
    out = OmegaConf.create(OmegaConf.to_container(acoustic, resolve=True))
    assert isinstance(out, DictConfig)
    net = out.netG
    if not str(net._target_).endswith(".NPSSMDNMultistreamParametricModel"):
        raise ValueError(f"{net._target_} is not supported")
    if not net.get("mgc_model_bap_conditioning", False):
        raise ValueError("train the acoustic model with mgc_model_bap_conditioning")
    net._target_ = "nnsvs.acoustic_models.TwoStateParametricModel"
    for m in (net.mgc_model, net.bap_model):
        m.in_dim += NUM_EDGE_FEATURES
        m.encoder.in_dim += NUM_EDGE_FEATURES
        m.sigma_data = config.diffusion.sigma_data
        m.sample_steps = list(config.diffusion.sample_steps)
    bap_dim = net.stream_sizes[3]
    for name, in_dim, out_dim in (
        ("edge_model", net.in_dim, NUM_EDGE_FEATURES),
        ("silent_model", net.bap_model.in_dim, net.stream_sizes[0] + bap_dim),
    ):
        net[name] = {
            **net.mgc_model.encoder,
            **config.small_models.encoder,
            "in_dim": in_dim,
            "out_dim": out_dim,
            "dropout": config.small_models[name].dropout,
        }
    return out


def load_acoustic_weights(
    model: TwoStateParametricModel, state: dict[str, torch.Tensor]
) -> None:
    """Load the weights of the acoustic model. The added inputs are ignored at first."""
    state = dict(state)
    for name, tail in (("bap_model", 0), ("mgc_model", model.stream_sizes[3])):
        # the first layer of FFConvLSTM, with and without the phoneme embedding
        keys = [f"{name}.encoder.{k}.weight" for k in ("fc_in", "ff.0")]
        key = next(k for k in keys if k in state)
        w = state[key]
        i = w.shape[1] - tail
        new = w.new_zeros(len(w), NUM_EDGE_FEATURES)
        state[key] = torch.cat([w[:, :i], new, w[:, i:]], 1)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith(("edge_model.", "silent_model."))]
    if missing or unexpected:
        raise ValueError(f"missing: {missing}, unexpected: {unexpected}")


def _load_wav(path: Path, sample_rate: int) -> np.ndarray:
    """Load a recording, resampled to the rate of the vocoder"""
    wav, fs = sf.read(path, dtype="float32")
    if fs != sample_rate:
        wav = librosa.resample(
            np.asarray(wav, np.float32), orig_sr=fs, target_sr=sample_rate
        )
    return wav


def _load_utterance(
    path: Path,
    config: DictConfig,
    stream_sizes: Sequence[int],
    reduction_factor: int,
    hop_length: int,
    sample_rate: int,
) -> Utterance | None:
    """Load an utterance and measure its edges"""
    name = path.name.removesuffix("-feats.npy")
    x, y = np.load(path), np.load(Path(config.out_dir) / path.name)
    n = min(len(x), len(y)) // reduction_factor * reduction_factor
    if n > config.max_frames:
        return None
    wav = _load_wav(Path(config.wav_dir) / f"{name}.wav", sample_rate)
    labels = hts.load(str(Path(config.label_dir) / f"{name}.lab"))
    phones = [
        (c.split("-", 1)[1].split("+", 1)[0], s / 1e7, e / 1e7)
        for s, e, c in zip(
            labels.start_times, labels.end_times, labels.contexts, strict=True
        )
    ]
    period = hop_length / sample_rate * 1000
    edges = find_edges(wav, sample_rate, phones, period)
    silent = np.zeros(n, bool)
    measured = silent_frames(wav, sample_rate, edges, period)[:n]
    silent[: len(measured)] = measured

    mgc, lf0, vuv, bap = np.split(y[:n], np.cumsum(stream_sizes)[:3], axis=1)
    return Utterance(
        name,
        x[:n].astype(np.float16),
        np.concatenate([mgc, bap], -1).astype(np.float16),
        lf0.astype(np.float32),
        vuv.astype(np.float32),
        edge_features(silent, edges).astype(np.float16),
        edge_targets(silent, edges).astype(np.float16),
    )


def load_data(
    config: DictConfig,
    stream_sizes: Sequence[int],
    reduction_factor: int,
    hop_length: int,
    sample_rate: int,
    min_frames: int,
) -> list[Utterance]:
    paths = sorted(Path(config.in_dir).glob("*-feats.npy"))
    load = partial(
        _load_utterance,
        config=config,
        stream_sizes=stream_sizes,
        reduction_factor=reduction_factor,
        hop_length=hop_length,
        sample_rate=sample_rate,
    )
    if config.num_workers > 0:
        with ProcessPoolExecutor(config.num_workers) as executor:
            data = list(executor.map(load, paths, chunksize=8))
    else:
        data = [load(p) for p in paths]
    out = [u for u in data if u is not None and len(u.x) > min_frames]
    if not out:
        raise ValueError(f"no utterances in {config.in_dir}")
    return out


def iter_batches(
    data: list[Utterance],
    max_frames: int,
    seed: list[int],
    device: torch.device,
    fill: str = "silent",
) -> Iterator[Batch]:
    """An epoch of mini-batches of similar lengths (see :func:`collate`)"""
    rng = np.random.default_rng(seed)
    length = np.array([len(u.x) for u in data])
    batches: list[list[int]] = [[]]
    for i in np.argsort(-length * rng.uniform(0.85, 1.15, len(data))):
        ids = [*batches[-1], int(i)]
        if batches[-1] and length[ids].max() * len(ids) > max_frames:
            batches.append([])
        batches[-1].append(int(i))
    for k in rng.permutation(len(batches)):
        batch = collate([data[i] for i in batches[k]], fill)
        # the lengths stay on the CPU (for packed sequences)
        yield {n: v if n == "lengths" else v.to(device) for n, v in batch.items()}


def collate(part: list[Utterance], fill: str) -> Batch:
    """Padded batch, the longest utterance first.

    The target is y, whose silent frames or sounding frames (``fill``) are interpolated.
    """
    part = sorted(part, key=lambda u: -len(u.x))
    out = {}
    for k in ("x", "y", "lf0", "vuv", "edges", "edge_targets"):
        feats = [torch.from_numpy(getattr(u, k)).float() for u in part]
        out[k] = pad_sequence(feats, batch_first=True)
    target = []
    for u in part:
        silent = u.edges[:, 2] > 0
        gap = silent if fill == "silent" else ~silent
        target.append(torch.from_numpy(fill_gaps(u.y, ~gap)).float())
    out["target"] = pad_sequence(target, batch_first=True)
    lengths = torch.tensor([len(u.x) for u in part])
    out["mask"] = (torch.arange(len(part[0].x))[None] < lengths[:, None])[..., None]
    return out | {"lengths": lengths}


def condition(batch: Batch) -> torch.Tensor:
    """Input of the BAP and the silent model"""
    return torch.cat([batch["x"], batch["lf0"], batch["edges"]], -1)


def train_small_model(
    name: str,
    model: nn.Module,
    data: list[Utterance],
    config: DictConfig,
    gap_weight: float,
    seed: int,
    device: torch.device,
    writer: SummaryWriter,
    logger: logging.Logger,
) -> None:
    """Train ``edge_model`` or ``silent_model`` with the schedule-free RAdam"""
    options = config.small_models[name]

    def inputs(batch: Batch) -> torch.Tensor:
        return batch["x"] if name == "edge_model" else condition(batch)

    def batches(epoch: int) -> Iterator[Batch]:
        max_frames = config.small_models.batch_max_frames
        return iter_batches(data, max_frames, [seed, epoch], device, "sound")

    optimizer = RAdamScheduleFree(
        model.parameters(),
        lr=options.lr,
        betas=(0.92, 0.98),
        weight_decay=options.weight_decay,
    )
    for epoch in range(1, options.epochs + 1):
        model.train()
        optimizer.train()
        total = []
        for batch in batches(epoch):
            x, lengths, mask = inputs(batch), batch["lengths"], batch["mask"]
            if name == "edge_model":
                error = F.binary_cross_entropy_with_logits(
                    model(x, lengths), batch["edge_targets"], reduction="none"
                )
            else:
                silent = batch["edges"][..., 2:3] > 0
                error = (model(x, lengths) - batch["target"]).abs()
                error = error * torch.where(silent, 1.0, gap_weight)
            loss = error.mean(-1, keepdim=True)[mask].mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), options.clip_norm)
            optimizer.step()
            total.append(loss.item())
        writer.add_scalar(f"Loss/{name}", np.mean(total), epoch)
        if epoch % 10 == 0 or epoch == options.epochs:
            logger.info("[%s] [Epoch %d]: loss %.4f", name, epoch, np.mean(total))
    optimizer.zero_grad()
    optimizer.eval()
    # the statistics of the averaged weights, on the whole training set
    data_bn = ((inputs(b), b["y"], b["lengths"]) for b in batches(0))
    recalibrate_batch_norm(model, data_bn, device)
    model.eval()


@torch.no_grad()
def check_vocoder(
    vocoder: FixedVocoder, data: list[Utterance], wav_dir: str, device: torch.device
) -> float:
    """Distance [dB] between the recordings and their resynthesis.

    It fails if the features do not fit to the vocoder (e.g. by another normalization),
    which the training itself can not notice.
    """
    out = []
    for u in data[:: max(1, len(data) // 4)][:4]:
        y, lf0, vuv = (
            torch.from_numpy(v[:1000]).float()[None].to(device)
            for v in (u.y, u.lf0, u.vuv)
        )
        wav = _load_wav(Path(wav_dir) / f"{u.name}.wav", vocoder.sample_rate)
        fake = vocoder(y, *vocoder.excitation(lf0[..., 0], vuv[..., 0]))
        real = torch.from_numpy(wav[: fake.shape[-1]])[None, None].to(device)
        fake = fake[..., : real.shape[-1]].float()
        out.append(float(spectral_distance(fake, real, (120, 240, 960, 1920))))
    error = float(np.mean(out))
    if error > VOCODER_ERROR:
        raise RuntimeError(f"the vocoder does not fit to the features: {error:.1f} dB")
    return error


def diffusion_models(
    model: TwoStateParametricModel,
) -> tuple[
    GaussianDiffusion, nn.Module, GaussianDiffusion | GroupedDiffusion, nn.Module
]:
    """(MGC model, its encoder, BAP model, its encoder), checked"""
    mgc, bap = model.mgc_model, model.bap_model
    if not isinstance(mgc, GaussianDiffusion) or mgc.encoder is None:
        raise TypeError("mgc_model must be a GaussianDiffusion with an encoder")
    if (
        not isinstance(bap, (GaussianDiffusion, GroupedDiffusion))
        or bap.encoder is None
    ):
        raise TypeError("bap_model must be a diffusion model with an encoder")
    return mgc, mgc.encoder, bap, bap.encoder


def sounding_step(
    model: TwoStateParametricModel,
    batch: Batch,
    config: DictConfig,
    wave_loss: WaveLoss,
    step: int,
    generator: torch.Generator,
    grad_scaler: torch.amp.GradScaler,
) -> dict[str, float]:
    """Backpropagate the losses of ``mgc_model`` and ``bap_model`` for a mini-batch"""
    y, target, mask = batch["y"], batch["target"], batch["mask"]
    silent = batch["edges"][..., 2:3] > 0
    B, device, mgc_dim = len(y), y.device, model.stream_sizes[0]

    mgc_model, mgc_encoder, bap_model, bap_encoder = diffusion_models(model)

    # One noise level per batch, uniform on a log scale
    sigma = mgc_model.sqrt_recipm1_alphas_cumprod[1:].log()
    u = float(torch.rand((), generator=generator))
    k = int((sigma - (sigma[0] + (sigma[-1] - sigma[0]) * u)).abs().argmin()) + 1
    level, t = min(int(u * NUM_LEVELS), NUM_LEVELS - 1), torch.full((B,), k).to(device)

    cond, bap = condition(batch), target[..., mgc_dim:]
    std = config.train.mgc_bap_noise * torch.rand(B, 1, 1, device=device)
    parts = (
        (
            mgc_model,
            mgc_encoder,
            torch.cat([cond, bap + std * torch.randn_like(bap)], -1),
            target[..., :mgc_dim],
        ),
        (bap_model, bap_encoder, cond, bap),
    )
    with torch.autocast("cuda", torch.float16, enabled=y.is_cuda):
        x0 = [
            m.estimate_x0(encoder(c, batch["lengths"]), v, t, torch.randn_like(v))
            for m, encoder, c, v in parts
        ]
    pred = torch.cat(x0, -1).float()

    # Loss on the features, its gradient, and that of the losses on the waveform
    leaf = pred.detach().requires_grad_()
    error = ((leaf - target) / mgc_model.x0_scale(t)).abs() * mask
    error = error * torch.where(silent, config.train.gap_weight, 1.0)
    per_frame = error[..., :mgc_dim].mean(-1) + error[..., mgc_dim:].mean(-1)
    loss = per_frame.sum() / mask.sum()
    grad = torch.autograd.grad(loss, leaf)[0]
    size = float(grad.norm(dim=-1)[mask[..., 0]].mean())
    wave_grad, logs = wave_loss(
        leaf,
        y,
        batch["lf0"][..., 0],
        batch["vuv"][..., 0],
        batch["lengths"],
        silent,
        size,
        level,
        step,
        generator,
    )
    pred.backward(grad_scaler.scale(grad + wave_grad))
    logs["features"] = loss.item()
    return {f"{k}/level{level}": v for k, v in logs.items()}


def train_sounding_models(
    model: TwoStateParametricModel,
    data: list[Utterance],
    config: DictConfig,
    vocoder: FixedVocoder,
    out_dir: Path,
    device: torch.device,
    writer: SummaryWriter,
    logger: logging.Logger,
) -> None:
    """Fine-tune ``mgc_model`` and ``bap_model`` with the losses on the waveform"""
    options = config.train
    # the same names as in the state dict of the model
    parts = nn.ModuleDict({k: getattr(model, k) for k in ("mgc_model", "bap_model")})
    parts.train()
    for m in parts.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()  # keep the statistics
    wave_loss = WaveLoss(
        vocoder,
        options.lr,
        dict(options.wave_weights),
        num_segments=options.num_segments,
        segment_frames=options.segment_frames,
        segments_per_pass=options.segments_per_pass,
        warmup_steps=min(500, options.max_steps // 10),
        level_frames=options.wave_level_frames,
    )
    optimizer = torch.optim.AdamW(
        parts.parameters(), options.lr, (0.8, 0.99), weight_decay=1e-4
    )
    grad_scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    average = {k: v.detach().clone() for k, v in parts.state_dict().items()}

    step, epoch, start = 0, 0, time.time()
    history: dict[str, list[float]] = {}
    while step < options.max_steps:
        epoch += 1
        for batch in iter_batches(
            data, config.data.batch_max_frames, [config.seed, epoch], device
        ):
            step += 1
            torch.manual_seed(config.seed + step)
            generator = torch.Generator().manual_seed(config.seed + step)
            for group in (*optimizer.param_groups, *wave_loss.optimizer.param_groups):
                group["lr"] = options.lr * min(1, step / 200)
            optimizer.zero_grad()
            logs = sounding_step(
                model, batch, config, wave_loss, step, generator, grad_scaler
            )
            grad_scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parts.parameters(), options.clip_norm)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            with torch.no_grad():
                decay = min(0.999, step / (step + 10))
                for k, v in parts.state_dict().items():
                    if v.is_floating_point():
                        average[k].lerp_(v, 1 - decay)

            last = step == options.max_steps
            for k, v in logs.items():
                history.setdefault(k, []).append(v)
            if step % options.log_interval_steps == 0 or last:
                means = {k: float(np.mean(v)) for k, v in sorted(history.items())}
                for k, v in means.items():
                    writer.add_scalar(f"Wave/{k}", v, step)
                text = ", ".join(f"{k} {v:.3f}" for k, v in means.items())
                if device.type == "cuda":
                    peak = torch.cuda.max_memory_allocated() / 2**30
                    text = f"GPU memory {peak:.1f} GB, {text}"
                logger.info("[Step %d] %.0f s: %s", step, time.time() - start, text)
                history.clear()
            if last or step % options.checkpoint_interval_steps == 0:
                state = model.state_dict() | average
                torch.save({"state_dict": state}, out_dir / "latest.pth")
                torch.save(
                    vocoder.discriminator.state_dict(), out_dir / "discriminator.pth"
                )
            if last:
                break
    parts.load_state_dict(average)


@hydra.main(version_base=None, config_path="conf/train_two_state", config_name="config")
def my_app(config: DictConfig) -> None:
    logger = getLogger(config.verbose)
    for group in (config.acoustic, config.data):
        for k, v in group.items():
            if isinstance(v, str):
                group[k] = to_absolute_path(v)
    logger.info(OmegaConf.to_yaml(config))
    init_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(config.train.gpu_memory_fraction)
    out_dir = Path(to_absolute_path(config.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(to_absolute_path(config.log_dir))

    acoustic = OmegaConf.load(config.acoustic.model_yaml)
    assert isinstance(acoustic, DictConfig)
    model_config = two_state_config(config, acoustic)
    OmegaConf.save(config, out_dir / "config.yaml")
    OmegaConf.save(model_config, out_dir / "model.yaml")
    model = instantiate(model_config.netG)
    state = torch.load(
        config.acoustic.checkpoint, map_location="cpu", weights_only=False
    )
    load_acoustic_weights(model, state["state_dict"])
    model.to(device).eval()

    sizes = list(model_config.stream_sizes)
    checkpoint = to_absolute_path(config.vocoder_checkpoint)
    vocoder = load_fixed_vocoder(checkpoint, config.data.out_scaler_path, sizes)
    vocoder.to(device)
    data = load_data(
        config.data,
        sizes,
        model.reduction_factor,
        vocoder.hop_length,
        vocoder.sample_rate,
        config.train.segment_frames,
    )
    silent = np.mean(np.concatenate([u.edges[:, 2] for u in data]))
    logger.info("%d utterances, %.1f %% silent", len(data), 100 * silent)
    error = check_vocoder(vocoder, data, config.data.wav_dir, device)
    logger.info("Recordings and their resynthesis: %.1f dB", error)

    for name in ("edge_model", "silent_model"):
        train_small_model(
            name,
            getattr(model, name),
            data,
            config,
            config.train.gap_weight,
            config.seed,
            device,
            writer,
            logger,
        )
    train_sounding_models(model, data, config, vocoder, out_dir, device, writer, logger)
    writer.close()


def load_fixed_vocoder(
    checkpoint: str, out_scaler_path: str, stream_sizes: Sequence[int]
) -> FixedVocoder:
    """Vocoder that takes the normalized features of the acoustic model"""
    scaler = joblib.load(out_scaler_path)
    mgc, lf0, vuv, _ = stream_sizes
    feats = np.r_[:mgc, mgc + lf0 + vuv : sum(stream_sizes)]
    directory = find_vocoder_dir(checkpoint)
    mean, scale = (
        np.load(directory / f"in_vocoder_scaler_{k}.npy")[feats]
        for k in ("mean", "scale")
    )
    return FixedVocoder(
        checkpoint,
        torch.from_numpy((scaler.mean_[feats] - mean) / scale),
        torch.from_numpy(scaler.scale_[feats] / scale),
        (float(scaler.mean_[mgc]), float(scaler.scale_[mgc])),
        (float(scaler.mean_[mgc + lf0]), float(scaler.scale_[mgc + lf0])),
    )


def entry() -> None:
    my_app()


if __name__ == "__main__":
    my_app()
