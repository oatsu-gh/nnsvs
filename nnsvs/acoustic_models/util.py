import numpy as np
import torch
from torch.nn import functional as F

from nnsvs.base import BaseModel, Lengths, PredictionType
from nnsvs.mdn import mdn_get_most_probable_sigma_and_mu


def predict_lf0_with_residual(
    in_feats: torch.Tensor,
    out_feats: torch.Tensor,
    in_lf0_idx: int = 300,
    in_lf0_min: float = 5.3936276,
    in_lf0_max: float = 6.491111,
    out_lf0_idx: int = 180,
    out_lf0_mean: float = 5.953093881972361,
    out_lf0_scale: float = 0.23435173188961034,
    residual_f0_max_cent: int = 600,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict log-F0 with residual.

    Args:
        in_feats (np.ndarray): input features
        out_feats (np.ndarray): output of an acoustic model
        in_lf0_idx (int): index of LF0 in input features
        in_lf0_min (float): minimum value of LF0 in the training data of input features
        in_lf0_max (float): maximum value of LF0 in the training data of input features
        out_lf0_idx (int): index of LF0 in output features
        out_lf0_mean (float): mean of LF0 in the training data of output features
        out_lf0_scale (float): scale of LF0 in the training data of output features
        residual_f0_max_cent (int): maximum value of residual LF0 in cent

    Returns:
        tuple: (predicted log-F0, residual log-F0)

    """
    # Denormalize lf0 from input musical score
    lf0_score = in_feats[:, :, in_lf0_idx].unsqueeze(-1)
    lf0_score_denorm = lf0_score * (in_lf0_max - in_lf0_min) + in_lf0_min

    # To avoid unbounded residual f0 that would potentially cause artifacts,
    # let's constrain the residual F0 to be in a certain range by the scaled tanh
    max_lf0_ratio = residual_f0_max_cent * np.log(2) / 1200

    if len(out_feats.shape) == 4:
        # MDN case (B, T, num_gaussians, C) -> (B, T, num_gaussians)
        lf0_residual = out_feats[:, :, :, out_lf0_idx]
    else:
        # (B, T, C) -> (B, T, 1)
        lf0_residual = out_feats[:, :, out_lf0_idx].unsqueeze(-1)
    lf0_residual = max_lf0_ratio * torch.tanh(lf0_residual)

    # Residual connection in the denormalized f0 domain
    lf0_pred_denorm = lf0_score_denorm + lf0_residual

    # Back to normalized f0
    lf0_pred = (lf0_pred_denorm - out_lf0_mean) / out_lf0_scale

    return lf0_pred, lf0_residual


def pad_inference(
    model: BaseModel,
    x: torch.Tensor,
    lengths: Lengths | None,
    reduction_factor: int,
    mode: str = "replicate",
    y: torch.Tensor | None = None,
    mdn: bool = False,
    model_kwargs: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run ``model(x, lengths, y)`` with the time axis padded to a multiple of
    ``reduction_factor`` and trim the outputs.

    ``model_kwargs`` are extra (B, T, D) tensors passed to the model as keyword
    arguments, padded in the same way as ``x``.
    """
    assert lengths is not None
    mod = int(max(lengths)) % reduction_factor
    pad = (reduction_factor - mod) % reduction_factor

    # Pad zeros to the end of the input features
    # so that the length of the input features is a multiple of the reduction factor
    if pad != 0:
        x_pad = F.pad(x, (0, 0, 0, pad), mode=mode)
        y_pad = F.pad(y, (0, 0, 0, pad), mode=mode) if y is not None else None
        model_kwargs = {
            k: F.pad(v, (0, 0, 0, pad), mode=mode)
            for k, v in (model_kwargs or {}).items()
        }
        if isinstance(lengths, torch.Tensor):
            lengths = lengths.clone()
        else:
            lengths = lengths.copy()
        lengths = [length + pad for length in lengths]  # ty: ignore[invalid-assignment]  # same element type as the input
    else:
        x_pad = x
        y_pad = y if y is not None else None
    out = model(x_pad, lengths, y_pad, **(model_kwargs or {}))
    # Residual F0 prediction: (out, lf0)
    if mdn:
        assert isinstance(out, tuple) and len(out) == 2
        # NOTE: need to parse per-stream output
        if (
            model.prediction_type() == PredictionType.MULTISTREAM_HYBRID
            and y_pad is not None
        ):
            if len(out[0]) == 4:
                mgc, lf0, vuv, bap = out[0]
                if isinstance(mgc, tuple) and len(mgc) == 3:
                    mgc = mdn_get_most_probable_sigma_and_mu(*mgc)[1]
                elif isinstance(mgc, tuple) and len(mgc) == 2:
                    mgc = mgc[1]
                if isinstance(bap, tuple) and len(bap) == 3:
                    bap = mdn_get_most_probable_sigma_and_mu(*bap)[1]
                elif isinstance(bap, tuple) and len(bap) == 2:
                    bap = bap[1]
                if pad != 0:
                    mgc = mgc[:, :-pad] if mgc.shape[1] > x.shape[1] else mgc
                    bap = bap[:, :-pad] if bap.shape[1] > x.shape[1] else bap
                    lf0 = lf0[:, :-pad] if lf0.shape[1] > x.shape[1] else lf0
                    vuv = vuv[:, :-pad] if vuv.shape[1] > x.shape[1] else vuv
                mu = torch.cat([mgc, lf0, vuv, bap], dim=-1)
            elif len(out[0]) == 3:
                mel, lf0, vuv = out[0]
                if isinstance(mel, tuple) and len(mel) == 3:
                    mel = mdn_get_most_probable_sigma_and_mu(*mel)[1]
                elif isinstance(mel, tuple) and len(mel) == 2:
                    mel = mel[1]
                if pad != 0:
                    mel = mel[:, :-pad] if mel.shape[1] > x.shape[1] else mel
                    lf0 = lf0[:, :-pad] if lf0.shape[1] > x.shape[1] else lf0
                    vuv = vuv[:, :-pad] if vuv.shape[1] > x.shape[1] else vuv
                mu = torch.cat([mel, lf0, vuv], dim=-1)
            else:
                raise ValueError(f"Invalid number of streams: {len(out)}")
            sigma = mu
        else:
            mu, sigma = out
            if pad != 0:
                mu = mu[:, :-pad]
                sigma = sigma[:, :-pad]
        out = (mu, sigma)
    else:
        if model.has_residual_lf0_prediction():
            out = out[0]
        # Multiple output: (out, out_fine)
        if isinstance(out, list):
            out = out[-1]
        if pad != 0:
            out = out[:, :-pad]

    return out
