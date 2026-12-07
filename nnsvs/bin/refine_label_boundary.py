"""Refine phoneme boundaries of a DB by the llsm HNR V/UV (see ``nnsvs.label_refine``).

Example (dry-run: report only)::

    nnsvs-refine-label-boundary --wav-dir data/wav --lab-dir data/lab --report r.json
"""

import argparse
import json
import logging
from pathlib import Path

from nnsvs import label_refine


def get_parser() -> argparse.ArgumentParser:
    d = label_refine.RefineConfig()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--wav-dir", required=True, help="<stem>.wav for each label")
    p.add_argument("--lab-dir", required=True, help="*.lab (mono or full-context)")
    p.add_argument("--out-dir", help="output label dir (omitted: dry-run)")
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
    p.add_argument("--correct-vuv", action="store_true", help="zero F0 away from notes")
    p.add_argument("--sample-rate", type=int, default=48000)
    p.add_argument("--f0-floor", type=float, default=70, help="songs without notes")
    p.add_argument("--f0-ceil", type=float, default=1200, help="songs without notes")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--top-n", type=int, default=20)
    return p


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
    fit = label_refine.FitConfig(
        sample_rate=a.sample_rate,
        f0_scan_method=a.f0_scan_method,
        correct_vuv=a.correct_vuv,
        f0_range=(a.f0_floor, a.f0_ceil),
    )
    pitch = None
    if a.pitch_lab_dir:
        pitch = [Path(a.pitch_lab_dir) / p.name for _, p in pairs]
    rep = label_refine.refine_db(
        [w for w, _ in pairs],
        [p for _, p in pairs],
        a.out_dir,
        cfg,
        fit,
        pitch,
        a.threshold,
        a.num_workers,
        a.top_n,
        a.fit_json,
    )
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
