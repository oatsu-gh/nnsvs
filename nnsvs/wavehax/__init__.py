import numpy as np
import torch
from omegaconf import DictConfig
from torch import nn


class WavehaxWrapper(nn.Module):
    def __init__(self, config: DictConfig, generator: nn.Module) -> None:
        super().__init__()
        self.generator = generator
        self.config = config

    @property
    def soft_voicing(self) -> bool:
        """Whether the vocoder takes a continuous F0 and a soft V/UV (0..1).

        True for ``wavehax.generators.SoftVoicingWavehaxGenerator``, trained on the
        features of ``nnsvs.soft_vuv``.
        """
        return type(self.generator).__name__ == "SoftVoicingWavehaxGenerator"

    def inference(self, f0: np.ndarray, aux_feats: torch.Tensor) -> torch.Tensor:
        """Inference for Wavehax

        Unlike USFGANWrapper, Wavehax needs no external excitation signal
        generator and no aux_context_window padding: the generator's own
        inference() synthesizes the harmonic prior internally from f0.

        Args:
            f0 (numpy.ndarray): F0 (T, 1)
            aux_feats (Tensor): Auxiliary features (T, C)

        """
        device = aux_feats.device

        cond = aux_feats.unsqueeze(0).transpose(2, 1).to(device)
        f0_t = torch.FloatTensor(f0).unsqueeze(0).transpose(2, 1).to(device)

        # generator is a wavehax Generator; nn.Module attributes are untyped
        return self.generator.inference(cond, f0_t)  # ty: ignore[not-callable]
