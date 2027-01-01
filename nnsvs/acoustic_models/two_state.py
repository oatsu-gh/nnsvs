"""Acoustic model that generates the silent and the sounding states separately."""

from typing import Any

import torch

from nnsvs.acoustic_models.multistream import NPSSMDNMultistreamParametricModel
from nnsvs.base import BaseModel, Lengths, PredictionType
from nnsvs.two_state import decode_edges, edge_features

NUM_EDGE_FEATURES = 3


class TwoStateParametricModel(NPSSMDNMultistreamParametricModel):
    """NPSS-like model whose MGC and BAP are switched between two states.

    ``edge_model`` predicts from the score where the voice is silent and where it starts
    or stops suddenly. ``mgc_model`` and ``bap_model`` generate the sounding frames, and
    ``silent_model`` the silent ones, so that the sound can not leak into the closure of
    a plosive or into a rest. LF0 and V/UV do not depend on the state.

    BAP is always predicted before MGC (``mgc_model_bap_conditioning``). The inputs are

    - ``edge_model``: x; its output are the logits of silent, start and stop
    - ``bap_model``, ``silent_model``: x, LF0 and the 3 edge features
      (:func:`nnsvs.two_state.edge_features`)
    - ``mgc_model``: x, LF0, the edge features and BAP

    The model has no joint training step: the parts are trained separately, with the
    edges measured in the recordings (:mod:`nnsvs.two_state`).

    Args:
        silent_model (BaseModel): Model for MGC and BAP (concatenated) of the silence.
        edge_model (BaseModel): Edge predictor.
        **kwargs: Passed to :class:`NPSSMDNMultistreamParametricModel`.
    """

    def __init__(
        self,
        *args: Any,  # noqa: ANN401
        silent_model: BaseModel,
        edge_model: BaseModel,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        if not kwargs.setdefault("mgc_model_bap_conditioning", True):
            raise ValueError("TwoStateParametricModel predicts BAP before MGC")
        super().__init__(*args, **kwargs)
        for name in ("mgc_model", "bap_model"):
            kind = getattr(self, name).prediction_type()
            if kind == PredictionType.PROBABILISTIC:
                raise ValueError(f"{name} must not be a mixture density network")
        self.silent_model = silent_model
        self.edge_model = edge_model

    def predict_edges(
        self, x: torch.Tensor, lengths: Lengths | None = None
    ) -> torch.Tensor:
        """Edge features (B, T, 3) predicted from the score"""
        prob = torch.sigmoid(self.edge_model.inference(x, lengths)).float()
        ends = [x.shape[1]] * len(x) if lengths is None else [int(n) for n in lengths]
        out = torch.zeros(*x.shape[:2], NUM_EDGE_FEATURES, device=x.device)
        for i, n in enumerate(ends):
            feats = edge_features(*decode_edges(prob[i, :n].cpu().numpy()))
            out[i, :n] = torch.from_numpy(feats)
        return out.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Lengths | None = None,
        y: torch.Tensor | None = None,
        edges: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Synthesize features. ``edges`` (B, T, 3) replaces the predicted edges."""
        if y is not None:
            raise NotImplementedError("TwoStateParametricModel has no training step")
        self._set_lf0_params()
        assert x.shape[-1] == self.in_dim, (
            f"Input dim {x.shape[-1]} does not match expected {self.in_dim}"
        )
        lf0 = self.lf0_model.inference(x, lengths)
        if self.lf0_model.prediction_type() == PredictionType.PROBABILISTIC:
            lf0 = lf0[0]
        if edges is None:
            edges = self.predict_edges(x, lengths)
        cond = torch.cat([x, lf0, edges], dim=-1)

        bap = self.bap_model.inference(cond, lengths)
        mgc = self.mgc_model.inference(torch.cat([cond, bap], dim=-1), lengths)
        silence = self.silent_model.inference(cond, lengths)
        silence = silence.split([mgc.shape[-1], bap.shape[-1]], dim=-1)
        silent = edges[:, :, 2:3] > 0
        mgc = torch.where(silent, silence[0], mgc)
        bap = torch.where(silent, silence[1], bap)

        vuv_cond = [x]
        if self.vuv_model_mgc_conditioning:
            vuv_cond.append(mgc)
        if self.vuv_model_lf0_conditioning:
            vuv_cond.append(lf0)
        if self.vuv_model_bap_conditioning:
            vuv_cond.append(bap[:, :, :1] if self.vuv_model_bap0_conditioning else bap)
        vuv = self.vuv_model.inference(torch.cat(vuv_cond, dim=-1), lengths)

        out = torch.cat([mgc, lf0, vuv, bap], dim=-1)
        assert out.shape[-1] == self.out_dim, (
            f"Output dim {out.shape[-1]} does not match expected {self.out_dim}"
        )
        return out, out
