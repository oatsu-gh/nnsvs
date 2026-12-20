"""Prepare normalized input/output features for the nucleus timing model.

Run from a recipe directory, e.g.::

    python nnsvs/bin/prepare_nucleus_timing.py --question_path <hed> --dump_dir dump/yoko

Outputs ``{dump_dir}/{org,norm}/<split>/{in,out}_nucleus_timing/<utt>-feats.npy``,
``{dump_dir}/{org,norm}/{in,out}_nucleus_timing_scaler.joblib``,
``{dump_dir}/norm/out_nucleus_timing_role_stats.json`` and per-song offsets in
``{data_dir}/song_offsets.tsv``. Outputs are already role-wise normalized in ``org``.
"""

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from nnmnkwii.io import hts
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from nnsvs.nucleus_timing import (
    MS,
    _notes,
    consonant_ratio,
    extract_targets,
    get_roles,
    nucleus_timing_features,
)
from nnsvs.score_features import resolve as resolve_score_features
from nnsvs.score_features import save_sidecar as save_score_sidecar

logger = logging.getLogger("prepare_nucleus_timing")


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--question_path", required=True)
    p.add_argument("--label_dir", default="data/acoustic", help="has label_phone_*")
    p.add_argument("--list_dir", default="data/list")
    p.add_argument("--train_set", default="train_no_dev")
    p.add_argument("--splits", nargs="+", default=["train_no_dev", "dev", "eval"])
    p.add_argument("--dump_dir", default="dump/yoko")
    p.add_argument("--data_dir", default="data/nucleus_timing")
    p.add_argument("--allowed_range", type=float, nargs=2, default=[-200, 200])
    p.add_argument("--allowed_range_rest", type=float, nargs=2, default=[-1000, 1000])
    p.add_argument("--no_offset_correction", action="store_true")
    p.add_argument("--frame_period", type=float, default=5)
    p.add_argument(
        "--linear_consonant",
        action="store_true",
        help="C targets are durations [ms] instead of log durations (old behavior)",
    )
    p.add_argument(
        "--score_features",
        default=None,
        help="numeric score features (nnsvs.score_features, e.g. note_v1; default off)",
    )
    return p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = get_parser().parse_args()
    shift = args.frame_period * MS
    score_features = resolve_score_features(args.score_features)
    binary_dict, numeric_dict = hts.load_question_set(
        args.question_path, append_hat_for_LL=False
    )
    lists = {
        s: (Path(args.list_dir) / f"{s}.list").read_text().split() for s in args.splits
    }
    utts = {}
    for name in dict.fromkeys(n for v in lists.values() for n in v):
        d = Path(args.label_dir)
        score = hts.load(str(d / f"label_phone_score/{name}.lab"))
        align = hts.load(str(d / f"label_phone_align/{name}.lab"))
        assert score.contexts == align.contexts, name
        note_indices, roles = get_roles(score)
        notes = _notes(note_indices, roles)
        s = np.asarray(score.start_times, dtype=np.float64)
        g = np.asarray(align.start_times, dtype=np.float64)
        sung = [n for _, n, _ in notes if score.contexts[n].startswith("v@")]
        utts[name] = (score, s, g, note_indices, roles, notes, (g - s)[sung] / MS)

    # per-song recording offset = per-song median vowel lag - global (train) median
    pooled = np.concatenate([utts[n][-1] for n in lists[args.train_set]])
    global_median = float(np.median(pooled))
    rows = ["utt\tmedian_vowel_lag_ms\toffset_ms\texcluded_notes\tnotes"]
    data, n_excl, n_notes = {}, 0, 0
    for name, (score, s, g, note_indices, roles, notes, lags) in utts.items():
        delta = 0.0
        if not args.no_offset_correction and len(lags) > 0:
            delta = round((np.median(lags) - global_median) * MS / shift) * shift
        g = g.copy()
        g[1:] -= delta
        end = float(score.end_times[-1])
        y = extract_targets(s, g, end, note_indices, roles, not args.linear_consonant)
        valid = np.ones(len(roles), dtype=bool)
        excl = 0
        for k, (a, n, b) in enumerate(notes):
            lo, hi = (
                args.allowed_range
                if score.contexts[n].startswith("v@")
                else args.allowed_range_rest
            )
            if k == 0:  # utterance start is fixed at inference
                valid[a:b] = False
            elif not lo <= y[n] <= hi:  # signed check
                valid[a:b] = False
                excl += 1
        n_excl += excl
        n_notes += len(notes) - 1
        rows.append(
            f"{name}\t{np.median(lags):.1f}\t{delta / MS:.1f}\t{excl}\t{len(notes)}"
        )
        data[name] = (y, valid, roles, consonant_ratio(s, g, note_indices, roles))
    logger.info("global median vowel lag: %.1f ms", global_median)
    logger.info("excluded notes (outliers): %d / %d", n_excl, n_notes)

    train = [data[n] for n in lists[args.train_set]]
    ys = np.concatenate([y[v] for y, v, _, _ in train])
    rs = np.concatenate([r[v] for _, v, r, _ in train])
    ratio = np.concatenate([c for *_, c in train])
    stats = {
        # roles absent from the training data (e.g. no T) fall back to 0 / 1
        "mean": [float(ys[rs == i].mean()) if any(rs == i) else 0.0 for i in range(3)],
        "std": [
            float(ys[rs == i].std()) or 1.0 if any(rs == i) else 1.0 for i in range(3)
        ],
        "global_median_vowel_lag_ms": global_median,
        "consonant_ratio_p95": float(np.percentile(ratio, 95)),
        "log_consonant": not args.linear_consonant,
    }
    logger.info("role stats: %s", stats)

    dump = Path(args.dump_dir)
    feats = {}
    for split, names in lists.items():
        for name in names:
            y, valid, roles, _ = data[name]
            mean = np.asarray(stats["mean"])[roles]
            std = np.asarray(stats["std"])[roles]
            # no per-frame loss mask in train.py: excluded notes target the role mean
            out = np.where(valid, (y - mean) / std, 0.0)[:, None].astype(np.float32)
            x = nucleus_timing_features(
                utts[name][0],
                binary_dict,
                numeric_dict,
                True,
                args.frame_period,
                score_features,
            )
            feats[split, name] = (x, out)

    scalers = {"in": MinMaxScaler(), "out": StandardScaler()}
    for name in lists[args.train_set]:
        x, out = feats[args.train_set, name]
        scalers["in"].partial_fit(x)
        scalers["out"].partial_fit(out)
    for (split, name), (x, out) in feats.items():
        for io, f in [("in", x), ("out", out)]:
            for kind, v in [("org", f), ("norm", scalers[io].transform(f))]:
                d = dump / kind / split / f"{io}_nucleus_timing"
                d.mkdir(parents=True, exist_ok=True)
                np.save(
                    d / f"{name}-feats.npy", v.astype(np.float32), allow_pickle=False
                )
    for split, kind in {(sp, k) for sp, _ in feats for k in ["org", "norm"]}:
        save_score_sidecar(dump / kind / split / "in_nucleus_timing", score_features)
    for io, sc in scalers.items():
        for kind in ["org", "norm"]:
            joblib.dump(sc, dump / kind / f"{io}_nucleus_timing_scaler.joblib")
    (dump / "norm/out_nucleus_timing_role_stats.json").write_text(
        json.dumps(stats, indent=2)
    )
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.data_dir) / "song_offsets.tsv").write_text("\n".join(rows) + "\n")
    logger.info("input dim: %d", next(iter(feats.values()))[0].shape[1])


if __name__ == "__main__":
    main()
