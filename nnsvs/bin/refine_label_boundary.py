"""Refine phoneme boundaries of a DB by the llsm HNR V/UV (see ``nnsvs.label_refine``).

Example (dry-run: report only)::

    nnsvs-refine-label-boundary --wav-dir data/wav --lab-dir data/lab --report r.json

Recipes (``recipes/_common/spsvs/refine_label_boundary.sh``) use ``--in-place``: the
original labels are kept in ``<lab_dir>_orig`` (also for ``--sync-dir``), and the
fit (``--fit-json``) is reused by stage 1 instead of ``nnsvs-fit-llsm-vuv``.
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import yaml

from nnsvs import label_refine


def get_parser() -> argparse.ArgumentParser:
    d = label_refine.RefineConfig()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--wav-dir", required=True, help="<stem>.wav for each label")
    p.add_argument("--lab-dir", required=True, help="*.lab (mono or full-context)")
    p.add_argument("--out-dir", help="output label dir (omitted: dry-run)")
    p.add_argument(
        "--in-place",
        action="store_true",
        help="overwrite --lab-dir (originals: <lab_dir>_orig)",
    )
    p.add_argument(
        "--sync-dir",
        action="append",
        default=[],
        help="other label dir with the same stems / times (e.g. duration, timelag); "
        "gets the same boundary moves (in place, originals: <dir>_orig)",
    )
    p.add_argument("--dry-run", action="store_true", help="never write labels")
    p.add_argument(
        "--acoustic-config",
        help="prepare_features acoustic yaml: f0_extractor, correct_vuv, res_type, "
        "vuv_auto_percentile, vuv_threshold_method, f0_margin_percentile",
    )
    p.add_argument("--report", help="report json (a .txt summary is written beside)")
    p.add_argument("--threshold", type=float, help="HNR threshold dB (default: fit)")
    p.add_argument("--search-ms", type=float, default=d.search_ms)
    p.add_argument("--min-ratio", type=float, default=d.min_ratio)
    p.add_argument("--growth-limit", type=float, default=d.growth_limit)
    p.add_argument("--fill-holes", type=int, default=d.fill_holes)
    p.add_argument("--pau-vowel-energy-db", type=float, default=d.pau_vowel_energy_db)
    p.add_argument(
        "--refine-v-pau",
        action="store_true",
        help="also move V->pau (not adopted: the original was best by listening)",
    )
    p.add_argument(
        "--pitch-lab-dir", help="full-context labels with notes (default: lab)"
    )
    p.add_argument("--fit-json", help="write the fit (llsm_fit_json format)")
    p.add_argument("--f0-scan-method", choices=("harvest", "dio"), default="harvest")
    p.add_argument(
        "--harvest-chunk",
        choices=("none", "scan", "all"),
        default="none",
        help="harvest in 30 s chunks (faster, less memory): 1st pass / both passes",
    )
    p.add_argument("--cache-dir", help="per-song F0 / HNR for prepare_features")
    p.add_argument("--correct-vuv", action="store_true", help="zero F0 away from notes")
    p.add_argument("--sample-rate", type=int, default=48000)
    p.add_argument("--f0-floor", type=float, default=70, help="songs without notes")
    p.add_argument("--f0-ceil", type=float, default=1200, help="songs without notes")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--top-n", type=int, default=20)
    return p


def _backup(d: Path) -> Path:
    """Copy ``d`` to ``<d>_orig`` (replaced) and return it."""
    orig = d.with_name(d.name + "_orig")
    shutil.rmtree(orig, ignore_errors=True)
    shutil.copytree(d, orig)
    return orig


def _sync(orig_labs: list[Path], refined_dir: Path, target_dir: Path) -> None:
    """Apply the moves of ``orig_labs`` -> ``refined_dir`` to ``target_dir``."""
    if not target_dir.is_dir():
        logging.warning("sync dir not found: %s", target_dir)
        return
    orig_dir = _backup(target_dir)
    for p in orig_labs:
        t = orig_dir / p.name
        if t.exists():
            orig = label_refine.Label.load(p)
            refined = label_refine.Label.load(refined_dir / p.name)
            out = label_refine.sync_label(orig, refined, label_refine.Label.load(t))
            out.save(target_dir / p.name)


def main(argv: list[str] | None = None) -> dict:
    a = get_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    labs = sorted(Path(a.lab_dir).glob("*.lab"))
    pairs = [(Path(a.wav_dir) / f"{p.stem}.wav", p) for p in labs]
    missing = [str(w) for w, _ in pairs if not w.exists()]
    if missing:
        logging.warning("skip %d labels without wav: %s", len(missing), missing[:5])
    pairs = [(w, p) for w, p in pairs if w.exists()]
    if not pairs:
        raise FileNotFoundError(f"no wav / lab pairs in {a.wav_dir}, {a.lab_dir}")
    cfg = label_refine.RefineConfig(
        search_ms=a.search_ms,
        min_ratio=a.min_ratio,
        growth_limit=a.growth_limit,
        fill_holes=a.fill_holes,
        pau_vowel_energy_db=a.pau_vowel_energy_db,
        refine_v_pau=a.refine_v_pau,
    )
    ac = {}
    if a.acoustic_config:
        ac = yaml.safe_load(Path(a.acoustic_config).read_text()) or {}
    fit = label_refine.FitConfig(
        sample_rate=a.sample_rate,
        f0_scan_method=a.f0_scan_method,
        f0_extractor=str(ac.get("f0_extractor", "harvest")),
        margin_percentile=tuple(ac.get("f0_margin_percentile", (1, 99))),
        vuv_percentile=float(ac.get("vuv_auto_percentile", 99.5)),
        threshold_method=str(ac.get("vuv_threshold_method", "vowel_fric_err")),
        correct_vuv=a.correct_vuv or bool(ac.get("correct_vuv", False)),
        f0_range=(a.f0_floor, a.f0_ceil),
        res_type=str(ac.get("res_type", "scipy")),
        harvest_chunk=a.harvest_chunk,
    )
    pitch = None
    if a.pitch_lab_dir:
        pitch = [Path(a.pitch_lab_dir) / p.name for _, p in pairs]
    lab_dir, out_dir = Path(a.lab_dir), a.out_dir
    labs = [p for _, p in pairs]
    if a.in_place and not a.dry_run:
        labs = [_backup(lab_dir) / p.name for p in labs]
        out_dir = lab_dir
    if a.dry_run:
        out_dir = None
    rep = label_refine.refine_db(
        [w for w, _ in pairs],
        labs,
        out_dir,
        cfg,
        fit,
        pitch,
        a.threshold,
        a.num_workers,
        a.top_n,
        a.fit_json,
        a.cache_dir,
    )
    if out_dir is not None:
        for d in map(Path, a.sync_dir):
            _sync(labs, Path(out_dir), d)
    text = label_refine.format_report(rep)
    print(text)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(rep, indent=2, ensure_ascii=False))
        Path(a.report).with_suffix(".txt").write_text(text + "\n")
    return rep


def entry() -> None:
    main()


if __name__ == "__main__":
    main()
