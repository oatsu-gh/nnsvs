"""Diffusion-based log-F0 model for cascaded multi-stream acoustic models."""

import numpy as np
import torch

from nnsvs.base import BaseModel, Lengths, PredictionType
from nnsvs.diffsinger.diffusion import GaussianDiffusion


class DiffusionResF0(BaseModel):
    """log-F0 prediction by a denoising diffusion model, residual to the score F0.

    The whole sequence is generated jointly (non-autoregressive), as a drop-in
    ``lf0_model`` of :class:`nnsvs.acoustic_models.NPSSMDNMultistreamParametricModel`.

    The target is mapped to [-1, 1] (the range assumed by ``diffusion``):

    - ``residual=True``: (log-F0 - score log-F0) / (``residual_f0_max_cent`` in log),
      i.e. the same bound as the scaled tanh of the residual F0 decoders.
    - ``residual=False``: normalized log-F0 / ``norm_scale``.

    Targets out of the range are clipped.

    Args:
        diffusion (GaussianDiffusion): diffusion model of ``out_dim=1``. Its own
            ``norm_scale`` must be 1 (the scaling is done here).
        residual (bool): predict the residual to the score F0.
        residual_f0_max_cent (int): bound of the residual F0 in cent.
        norm_scale (float): bound of the normalized log-F0 (``residual=False``).
        in_lf0_idx (int): index of lf0 in input features
        in_lf0_min (float): minimum of lf0 in the training data of input features
        in_lf0_max (float): maximum of lf0 in the training data of input features
        out_lf0_mean (float): mean of lf0 in the training data of output features
        out_lf0_scale (float): scale of lf0 in the training data of output features
    """

    def __init__(
        self,
        diffusion: GaussianDiffusion,
        residual: bool = True,
        residual_f0_max_cent: int = 600,
        norm_scale: float = 4.0,
        # NOTE: set by the parent model (_set_lf0_params)
        in_lf0_idx: int = 300,
        in_lf0_min: float = 5.3936276,
        in_lf0_max: float = 6.491111,
        out_lf0_mean: float = 5.953093881972361,
        out_lf0_scale: float = 0.23435173188961034,
    ) -> None:
        super().__init__()
        assert diffusion.out_dim == 1, "diffusion.out_dim must be 1"
        assert diffusion.norm_scale == 1, "diffusion.norm_scale must be 1"
        self.diffusion = diffusion
        self.residual = residual
        self.max_lf0_ratio = residual_f0_max_cent * np.log(2) / 1200
        self.norm_scale = norm_scale
        self.in_lf0_idx = in_lf0_idx
        self.in_lf0_min = in_lf0_min
        self.in_lf0_max = in_lf0_max
        self.out_lf0_mean = out_lf0_mean
        self.out_lf0_scale = out_lf0_scale

    def prediction_type(self) -> PredictionType:
        return PredictionType.DIFFUSION

    def has_residual_lf0_prediction(self) -> bool:
        return True

    def _score_lf0(self, x: torch.Tensor) -> torch.Tensor:
        """Score log-F0 (B, T, 1), denormalized."""
        lf0_score = x[:, :, self.in_lf0_idx].unsqueeze(-1)
        return lf0_score * (self.in_lf0_max - self.in_lf0_min) + self.in_lf0_min

    def _to_unit(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Normalized log-F0 (B, T, 1) -> target in [-1, 1]."""
        if self.residual:
            lf0 = y * self.out_lf0_scale + self.out_lf0_mean
            unit = (lf0 - self._score_lf0(x)) / self.max_lf0_ratio
        else:
            unit = y / self.norm_scale
        return unit.clamp(-1.0, 1.0)

    def _from_unit(self, x: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
        """Target in [-1, 1] -> normalized log-F0 (B, T, 1)."""
        if self.residual:
            lf0 = self._score_lf0(x) + unit * self.max_lf0_ratio
            return (lf0 - self.out_lf0_mean) / self.out_lf0_scale
        return unit * self.norm_scale

    def forward(
        self,
        x: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], None]:
        """Training step.

        Returns:
            ((noise, predicted noise), None): no residual for the pitch regularization.
        """
        assert y is not None, "y is required for training"
        return self.diffusion(x, lengths, self._to_unit(x, y)), None

    def inference(
        self, x: torch.Tensor, lengths: Lengths | None = None
    ) -> torch.Tensor:
        unit = self.diffusion.inference(x, lengths).clamp(-1.0, 1.0)
        return self._from_unit(x, unit)
