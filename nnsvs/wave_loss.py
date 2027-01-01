"""Losses of an acoustic model on the waveform of a fixed vocoder.

The predicted and the recorded features are synthesized by the same wavehax from the same
excitation (noise and phase), so that the two waveforms differ only by the features. They
are compared by their spectra and by the discriminators of the vocoder.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F

LOSSES = ("spectral", "gan")


def spectral_distance(
    x: torch.Tensor, y: torch.Tensor, win_lengths: Sequence[int]
) -> torch.Tensor:
    """Mean difference [dB] of the log spectra of (B, 1, T), averaged over the windows"""
    out = torch.zeros((), device=x.device)
    for n in win_lengths:
        window = torch.hann_window(n, device=x.device)
        a, b = (
            torch.stft(z[:, 0], n, n // 4, window=window, return_complex=True)
            .abs()
            .clamp(min=1e-4)
            .log10()
            for z in (x, y)
        )
        out = out + 20 * F.l1_loss(a, b)
    return out / len(win_lengths)


def slow_part(x: torch.Tensor, weight: torch.Tensor, frames: int) -> torch.Tensor:
    """Moving average over ``frames`` (odd) of (B, T, D), without frames of weight 0"""

    def pool(z: torch.Tensor) -> torch.Tensor:
        return F.avg_pool1d(z.transpose(1, 2), frames, 1, frames // 2).transpose(1, 2)

    return pool(x * weight) / pool(weight).clamp(min=0.5 / frames)


class FixedVocoder(nn.Module):
    """wavehax with soft voicing, whose generator is not trained.

    Args:
        checkpoint (str or Path): training checkpoint of wavehax (with the
            discriminator), next to or one level below its ``config.yaml``.
        mean, scale (torch.Tensor): map the normalized features of the acoustic model
            (MGC and BAP) to those of the vocoder: ``x * scale + mean``
        lf0, vuv (tuple): (mean, scale) of LF0 and V/UV in the acoustic model
    """

    mean: torch.Tensor
    scale: torch.Tensor

    def __init__(
        self,
        checkpoint: str | Path,
        mean: torch.Tensor,
        scale: torch.Tensor,
        lf0: tuple[float, float],
        vuv: tuple[float, float],
    ) -> None:
        super().__init__()
        from wavehax.generators import SoftVoicingWavehaxGenerator

        config = OmegaConf.load(find_vocoder_dir(checkpoint) / "config.yaml")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
        self.generator = instantiate(config.generator)
        self.discriminator = instantiate(config.discriminator)
        if type(self.generator) is not SoftVoicingWavehaxGenerator:
            raise ValueError("the vocoder must be a SoftVoicingWavehaxGenerator")
        for name in ("generator", "discriminator"):
            weights = {k.removeprefix("_orig_mod."): v for k, v in state[name].items()}
            getattr(self, name).load_state_dict(weights)
        self.generator.requires_grad_(requires_grad=False)
        self.register_buffer("mean", mean.float())
        self.register_buffer("scale", scale.float())
        self.lf0, self.vuv = lf0, vuv
        self.hop_length: int = self.generator.hop_length
        self.sample_rate: int = self.generator.sample_rate

    def excitation(
        self, lf0: torch.Tensor, vuv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(excitation, voicing) from the normalized LF0 and V/UV (B, T)"""
        from wavehax.generators.soft_voicing import generate_soft_pcph

        f0 = (lf0.float() * self.lf0[1] + self.lf0[0]).exp()[:, None]
        v = (vuv.float() * self.vuv[1] + self.vuv[0]).clamp(0, 1)[:, None]
        return generate_soft_pcph(f0, v, self.hop_length, self.sample_rate), v

    def forward(
        self, feats: torch.Tensor, excitation: torch.Tensor, voicing: torch.Tensor
    ) -> torch.Tensor:
        """Normalized MGC and BAP (B, T, D) to waveform (B, 1, T * hop_length)"""
        from wavehax.generators import WavehaxGenerator

        cond = (feats * self.scale + self.mean).transpose(1, 2)
        self.generator.prior_generator = lambda _: excitation
        return WavehaxGenerator.forward(
            self.generator, torch.cat([cond, voicing], 1), voicing
        )[0]


def find_vocoder_dir(checkpoint: str | Path) -> Path:
    """Directory of ``config.yaml`` and ``in_vocoder_scaler_*.npy`` of a checkpoint"""
    for d in (Path(checkpoint).parent, Path(checkpoint).parent.parent):
        if (d / "config.yaml").exists():
            return d
    raise FileNotFoundError(f"config.yaml of {checkpoint}")


class WaveLoss(nn.Module):
    """Gradient of the waveform losses with respect to the features.

    The gradient depends much on the noise level of the diffusion and on the loss. It is
    therefore scaled, for each level and loss, so that its size per frame is ``weights``
    times the size of the gradient of the feature loss.

    Wherever a prediction is not exact, both losses are smaller with less noise (breath),
    because its random details do not match those of the recording. With
    ``level_frames``, they see only the fast movements: the slow part of the difference
    from the recording is removed before the synthesis. The level of the noise and the
    voice is then learned only from the feature loss.

    Args:
        vocoder (FixedVocoder): vocoder.
        lr (float): learning rate of the discriminator.
        weights (dict): weight of each of ``LOSSES``. 0 disables the loss.
        win_lengths (list): windows of the spectral loss [samples].
        num_segments (int): number of segments per step.
        segment_frames (int): length of a segment.
        segments_per_pass (int): segments synthesized at once (GPU memory).
        warmup_steps (int): steps in which only the discriminator is trained.
        level_frames (int): window of the slow part [frames] (odd). 0: do not remove it.
    """

    def __init__(
        self,
        vocoder: FixedVocoder,
        lr: float = 1e-4,
        weights: dict[str, float] | None = None,
        win_lengths: Sequence[int] = (120, 240, 960, 1920),
        num_segments: int = 12,
        segment_frames: int = 120,
        segments_per_pass: int = 6,
        warmup_steps: int = 500,
        level_frames: int = 0,
    ) -> None:
        from wavehax.losses import AdversarialLoss, FeatureMatchingLoss

        super().__init__()
        self.vocoder = vocoder
        self.weights = dict.fromkeys(LOSSES, 1.0) | (weights or {})
        if set(self.weights) != set(LOSSES):
            raise ValueError(f"weights must be given for {LOSSES}: {self.weights}")
        if level_frames and level_frames % 2 == 0:
            raise ValueError(f"level_frames must be odd or 0: {level_frames}")
        self.level_frames = level_frames
        self.win_lengths = win_lengths
        self.num_segments = num_segments
        self.segment_frames = segment_frames
        self.segments_per_pass = segments_per_pass
        self.warmup_steps = warmup_steps
        self.adversarial = AdversarialLoss(loss_type="hinge")
        self.feature_matching = FeatureMatchingLoss()
        self.optimizer = torch.optim.AdamW(
            vocoder.discriminator.parameters(), lr, (0.8, 0.9), weight_decay=0
        )
        self.sizes: dict[tuple[str, int], float] = {}

    def _segments(
        self, lengths: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        """Index (num_segments, 2): utterance and first frame, uniform over the frames"""
        last = (lengths - self.segment_frames).clamp(min=0)
        utt = torch.multinomial(
            last.double() + 1e-9, self.num_segments, True, generator=generator
        )
        u = torch.rand(self.num_segments, generator=generator, dtype=torch.double)
        return torch.stack([utt, (u * (last[utt] + 1)).long()], -1)

    def _crop(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return torch.stack([x[i, s : s + self.segment_frames] for i, s in index])

    def _losses(
        self, fake: torch.Tensor, real: torch.Tensor, scale: float
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        """Losses of the features, and that of the discriminator (also backpropagated)"""
        losses = {}
        if self.weights["spectral"] > 0:
            losses["spectral"] = spectral_distance(fake, real, self.win_lengths)
        if self.weights["gan"] <= 0:
            return losses, None
        with torch.autocast("cuda", torch.bfloat16, enabled=fake.is_cuda):
            out_fake, maps_fake = self.vocoder.discriminator(fake)
            out_real, maps_real = self.vocoder.discriminator(real)
            loss_d = sum(self.adversarial(out_fake, out_real))
            losses["gan"] = self.adversarial(out_fake) + 2 * self.feature_matching(
                maps_fake, maps_real
            )
        params = list(self.vocoder.discriminator.parameters())
        (loss_d * scale).backward(inputs=params, retain_graph=True)
        return losses, loss_d.detach()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        lf0: torch.Tensor,
        vuv: torch.Tensor,
        lengths: torch.Tensor,
        fixed: torch.Tensor,
        size: float,
        level: int,
        step: int,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Train the discriminator for a step, and return the gradient for ``pred``.

        Args:
            pred, target (torch.Tensor): normalized MGC and BAP (B, T, D). ``pred`` must
                be a leaf that requires grad.
            lf0, vuv (torch.Tensor): normalized LF0 and V/UV of the recording (B, T)
            lengths (torch.Tensor): (B,), on the CPU
            fixed (torch.Tensor): (B, T, 1), frames where the target is synthesized
                instead of the prediction
            size (float): mean norm per frame of the gradient of the feature loss
            level (int): noise level, an index for the scaling
            step (int): training step, from 1
            generator (torch.Generator): random numbers on the CPU, for the segments

        Returns:
            tuple: gradient (B, T, D), and values for logging
        """
        shown = pred
        if self.level_frames:
            inside = torch.arange(pred.shape[1])[None] < lengths[:, None]
            weight = (inside.to(pred.device)[..., None] & ~fixed).to(pred.dtype)
            shown = pred - slow_part(pred - target, weight, self.level_frames)
        shown = torch.where(fixed, target, shown)
        grads: dict[str, torch.Tensor] = {}
        logs: dict[str, float] = {}
        index = self._segments(lengths, generator)
        self.optimizer.zero_grad()
        for part in index.split(self.segments_per_pass):
            ratio = len(part) / self.num_segments
            with torch.autocast("cuda", torch.bfloat16, enabled=pred.is_cuda):
                with torch.no_grad():
                    source = self.vocoder.excitation(
                        self._crop(lf0, part), self._crop(vuv, part)
                    )
                    real = self.vocoder(self._crop(target, part), *source)
                fake = self.vocoder(self._crop(shown, part), *source)
            losses, loss_d = self._losses(fake.float(), real.float(), ratio)
            if loss_d is not None:
                logs["discriminator"] = (
                    logs.get("discriminator", 0) + loss_d.item() * ratio
                )
            for name, loss in losses.items():
                logs[name] = logs.get(name, 0) + loss.item() * ratio
                if name == "gan" and step <= self.warmup_steps:
                    continue
                g = torch.autograd.grad(loss, pred, retain_graph=True)[0]
                grads[name] = grads.get(name, 0) + g * ratio
        if self.weights["gan"] > 0:
            nn.utils.clip_grad_norm_(self.vocoder.discriminator.parameters(), 10)
            self.optimizer.step()

        out = torch.zeros_like(pred)
        for name, g in grads.items():
            norm = g.norm(dim=-1)
            now = float(norm.sum() / (norm > 0).sum().clamp(min=1))
            if not 0 < now < float("inf"):
                continue
            old = self.sizes.get((name, level), now)
            self.sizes[name, level] = 0.98 * old + 0.02 * now
            out += g * (self.weights[name] * size / self.sizes[name, level])
        return out, logs
