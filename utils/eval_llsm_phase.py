"""Evaluate predicted LLSM phase and PSDRES against reference features.

Phase metrics are reported for the prediction (``pred``) and for the LF-model
phase baseline (``lf``); PSDRES fluctuation metrics for the prediction, for the
prediction + sampled fluctuation (``stoch``, if PSDRES statistics are predicted)
and for the all-mean baseline (``mean``). See ``nnsvs.llsm.phase_report`` and
``nnsvs.llsm.psdres_report``.

Examples (from a recipe directory, e.g. recipes/nit-song070/test-48k-llsm)::

    # predictions of a trained acoustic model (ground-truth timing)
    python ../../../utils/eval_llsm_phase.py dump/yoko/org/eval/out_acoustic \\
        --model_dir exp/yoko/acoustic_nnsvs_llsm_test \\
        --in_dir dump/yoko/norm/eval/in_acoustic \\
        --out_scaler dump/yoko/norm/out_acoustic_scaler.joblib

    # pre-computed (unnormalized) predicted features with the same file names
    python ../../../utils/eval_llsm_phase.py REF_DIR --pred_dir PRED_DIR
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from nnsvs import llsm


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("ref_dir", type=Path, help="Unnormalized reference features")
    parser.add_argument("--pred_dir", type=Path, help="Unnormalized predictions")
    parser.add_argument("--model_dir", type=Path, help="Dir with model.yaml")
    parser.add_argument("--checkpoint", default="latest.pth", help="In model_dir")
    parser.add_argument("--in_dir", type=Path, help="Normalized input features")
    parser.add_argument("--out_scaler", type=Path, help="Output scaler (joblib)")
    parser.add_argument("--sample_rate", type=int, default=48000)
    parser.add_argument("--max_utts", type=int, default=-1)
    return parser


def _predictor(args: argparse.Namespace) -> Callable[[str], np.ndarray]:
    """Return a function utt_id -> unnormalized prediction (T, 277)."""
    if args.pred_dir is not None:
        return lambda utt: np.load(args.pred_dir / f"{utt}-feats.npy")

    import hydra
    import joblib
    import torch
    from omegaconf import OmegaConf

    if args.model_dir is None or args.in_dir is None or args.out_scaler is None:
        raise ValueError("--pred_dir or --model_dir/--in_dir/--out_scaler required")
    config = OmegaConf.load(args.model_dir / "model.yaml")
    model = hydra.utils.instantiate(config.netG)
    ckpt = torch.load(args.model_dir / args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = joblib.load(args.out_scaler)

    @torch.no_grad()
    def predict(utt: str) -> np.ndarray:
        x = torch.from_numpy(np.load(args.in_dir / f"{utt}-feats.npy")).float()
        y = model.inference(x.unsqueeze(0), [len(x)])
        if isinstance(y, (tuple, list)):
            y = y[0]
        return scaler.inverse_transform(y.squeeze(0).cpu().numpy())

    return predict


def main(argv: list[str] | None = None) -> None:
    args = get_parser().parse_args(argv)
    fs = args.sample_rate
    predict = _predictor(args)
    paths = sorted(args.ref_dir.glob("*-feats.npy"))
    if args.max_utts > 0:
        paths = paths[: args.max_utts]
    scores: dict[str, list[float]] = {}
    for path in paths:
        utt = path.name.removesuffix("-feats.npy")
        hmc, lf0, vuv, src = llsm.split_features(np.load(path).astype(np.float64))
        pred = predict(utt)
        p_src = llsm.split_features(np.asarray(pred, np.float64)[: len(src)])[3]
        ref = llsm.decode(hmc, lf0, vuv, src, fs, psdres_sampling=False)
        ph, res = llsm.SRC_SLICES["phase"], llsm.SRC_SLICES["psdres"]
        report = llsm.phase_report(ref, p_src[:, ph], fs)
        stats = p_src[:, llsm.SRC_DIM :] if p_src.shape[1] > llsm.SRC_DIM else None
        psdres = llsm.psdres_report(src[:, res], p_src[:, res], fs, stats)
        report.update({f"psdres_{k}": v for k, v in psdres.items()})
        for k, v in report.items():
            scores.setdefault(k, []).append(v)
        print(
            f"{utt}: harmonic SNR {report['pred/harmonic_snr_db']:.2f} dB", flush=True
        )

    if not scores:
        sys.exit(f"no *-feats.npy in {args.ref_dir}")
    names = sorted({k.split("/", 1)[1] for k in scores if k.startswith("pred/")})
    print(f"\n| phase metric ({len(paths)} utts) | pred | LF baseline |\n|---|---|---|")
    for n in names:
        print(f"| {n} | {np.mean(scores[f'pred/{n}']):.4f} | ", end="")
        print(f"{np.mean(scores[f'lf/{n}']):.4f} |")
    names = sorted({k.split("/", 1)[1] for k in scores if k.startswith("psdres_pred/")})
    cols = [c for c in ("pred", "stoch", "mean") if f"psdres_{c}/{names[0]}" in scores]
    print(f"\n| PSDRES metric | {' | '.join(cols)} |\n|---|{'---|' * len(cols)}")
    for n in names:
        vals = " | ".join(f"{np.mean(scores[f'psdres_{c}/{n}']):.4f}" for c in cols)
        print(f"| {n} | {vals} |")


if __name__ == "__main__":
    main()
