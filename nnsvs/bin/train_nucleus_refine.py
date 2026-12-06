"""Train the note-context refiner (second stage) of a trained nucleus timing model.

Run from a recipe directory after ``run_nucleus_timing.sh``, e.g.::

    python nnsvs/bin/train_nucleus_refine.py --question_path <hed> \\
        --exp_dir exp/yoko/nucleus_timing_vp_mdn

The first stage is frozen. Targets are its residuals of the N offset of sung notes
(ground truth corrected by ``{data_dir}/song_offsets.tsv`` as in the first stage).
Saves ``{exp_dir}/refine/model.pth`` (load with ``nnsvs.nucleus_refine``).
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from nnmnkwii.io import hts

from nnsvs.nucleus_refine import FEATURES, NoteRefiner, note_features
from nnsvs.nucleus_timing import (
    MS,
    _notes,
    get_roles,
    load_nucleus_timing,
    predict_nucleus_values,
)

logger = logging.getLogger("train_nucleus_refine")


def get_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--question_path", required=True)
    p.add_argument("--exp_dir", required=True, help="first-stage exp dir")
    p.add_argument("--checkpoint", default="best_loss.pth")
    p.add_argument("--point", default="median", choices=["top", "median", "mean"])
    p.add_argument("--label_dir", default="data/acoustic")
    p.add_argument("--list_dir", default="data/list")
    p.add_argument("--data_dir", default="data/nucleus_timing")
    p.add_argument("--out_dir", default=None, help="default: {exp_dir}/refine")
    p.add_argument("--allowed_range", type=float, nargs=2, default=[-200, 200])
    p.add_argument("--hidden_dim", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--max_correction", type=float, default=40.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--segment", type=int, default=64, help="notes per training crop")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    return p


def load_split(args: argparse.Namespace, names: list[str], kw: dict) -> list:
    """(features, residual target [ms], mask) of each utterance."""
    offsets = {}
    tsv = Path(args.data_dir) / "song_offsets.tsv"
    if tsv.exists():
        for line in tsv.read_text().splitlines()[1:]:
            name, _, off, *_ = line.split("\t")
            offsets[name] = float(off)
    binary_dict, numeric_dict = hts.load_question_set(
        args.question_path, append_hat_for_LL=False
    )
    out = []
    for name in names:
        score = hts.load(f"{args.label_dir}/label_phone_score/{name}.lab")
        align = hts.load(f"{args.label_dir}/label_phone_align/{name}.lab")
        note_indices, roles = get_roles(score)
        notes = _notes(note_indices, roles)
        s = np.asarray(score.start_times, dtype=np.float64)
        g = np.asarray(align.start_times, dtype=np.float64) - offsets.get(name, 0) * MS
        y, sigma, semitone = predict_nucleus_values(
            "cpu", score, binary_dict, numeric_dict, point=args.point, **kw
        )
        sung = np.array([score.contexts[n].startswith("v@") for _, n, _ in notes])
        nuc = np.array([n for _, n, _ in notes])
        gt = (g[nuc] - s[nuc]) / MS
        lo, hi = args.allowed_range
        mask = sung & (gt >= lo) & (gt <= hi)
        mask[0] = False  # utterance start is fixed at inference
        f = note_features(notes, sung, y, sigma, s, score.end_times[-1], semitone)
        out.append((f, (gt - y[nuc]).astype(np.float32), mask))
    return out


def batch(items: list) -> tuple[torch.Tensor, ...]:
    """Pad (features, target, mask) items."""
    n = max(len(f) for f, _, _ in items)
    x = torch.zeros(len(items), n, len(FEATURES))
    t = torch.zeros(len(items), n)
    m = torch.zeros(len(items), n, dtype=torch.bool)
    for i, (f, r, k) in enumerate(items):
        x[i, : len(f)] = torch.from_numpy(f)
        t[i, : len(f)] = torch.from_numpy(r)
        m[i, : len(f)] = torch.from_numpy(k)
    return x, t, m, torch.tensor([len(f) for f, _, _ in items])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = get_parser().parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    kw = load_nucleus_timing(args.exp_dir, args.checkpoint)
    lists = {
        s: (Path(args.list_dir) / f"{s}.list").read_text().split()
        for s in ["train_no_dev", "dev"]
    }
    train = load_split(args, lists["train_no_dev"], kw)
    dev = batch(load_split(args, lists["dev"], kw))
    n_notes = sum(len(f) for f, _, _ in train)
    steps = max(1, n_notes // (args.segment * args.batch_size))

    config = {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "max_correction": args.max_correction,
    }
    model = NoteRefiner(**config)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=args.weight_decay)

    def dev_loss() -> float:
        x, t, m, n = dev
        with torch.no_grad():
            return float((model.eval()(x, n) - t)[m].abs().mean())

    best, best_ep = dev_loss(), 0  # epoch 0 = no correction (first stage only)
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    logger.info("dev MAE of first stage (no correction): %.2f ms", best)
    for ep in range(1, args.max_epochs + 1):
        model.train()
        total = 0.0
        for _ in range(steps):
            crops = []
            for i in rng.integers(len(train), size=args.batch_size):
                f, r, k = train[i]
                a = int(rng.integers(max(1, len(f) - args.segment + 1)))
                crops.append(
                    (
                        f[a : a + args.segment],
                        r[a : a + args.segment],
                        k[a : a + args.segment],
                    )
                )
            x, t, m, n = batch(crops)
            loss = (model(x, n) - t)[m].abs().mean()  # L1 = MAE of vowel onsets
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss)
        d = dev_loss()
        if d < best:
            best, best_ep = d, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        logger.info(
            "epoch %d train %.2f dev %.2f (best %.2f @%d)",
            ep,
            total / steps,
            d,
            best,
            best_ep,
        )
        if ep - best_ep >= args.patience:
            break
    model.load_state_dict(best_state)
    out = Path(args.out_dir or Path(args.exp_dir) / "refine")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config,
            "point": args.point,
            "stage1_checkpoint": args.checkpoint,
            "best_epoch": best_ep,
            "dev_mae": best,
        },
        out / "model.pth",
    )
    logger.info(
        "saved %s (best epoch %d, dev MAE %.2f ms)", out / "model.pth", best_ep, best
    )


if __name__ == "__main__":
    main()
