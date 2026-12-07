"""Fit llsm V/UV threshold and F0 search margin from the training utterances.

Takes the same config as ``prepare_features`` (``utt_list`` = training list) and
writes ``acoustic.llsm_fit_json``, which ``prepare_features`` reads for
``vuv_hnr_threshold: auto`` / ``f0_range_margin: auto``.
"""

import json
import logging
from concurrent.futures import ProcessPoolExecutor

import hydra
import numpy as np
from hydra.utils import to_absolute_path
from nnmnkwii.datasets import FileSourceDataset
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

from nnsvs import llsm
from nnsvs.bin.prepare_features import make_llsm_source
from nnsvs.logger import getLogger


def _fit_one(source: FileSourceDataset, idx: int) -> dict[str, np.ndarray]:
    wav_path, label_path = source.collected_files[idx]
    return source.file_data_source.fit_utterance(wav_path, label_path)


def fit(
    stats: list[dict[str, np.ndarray]],
    percentile: float,
    method: str = "vowel_pct",
    margin_percentile: tuple[float, float] = (1, 99),
) -> dict[str, object]:
    cat = {k: np.concatenate([s[k] for s in stats]) for k in stats[0]}
    th, rates = llsm.fit_vuv_threshold(
        cat["hnr"], cat["voiced"], cat["phones"], cat["core"], percentile
    )
    margin = llsm.fit_f0_margin(cat["semitones"], *margin_percentile)
    log = logging.getLogger("nnsvs")
    th_eer = llsm.fit_vuv_threshold_eer(
        cat["hnr"], cat["voiced"], cat["phones"], cat["core"], cat["fric"]
    )
    thresholds = {"vowel_pct": th, "fric_eer": th_eer}
    if method not in thresholds:
        raise ValueError(f"unknown vuv_threshold_method: {method}")
    rates_by_method = {"vowel_pct": rates}
    if not np.isnan(th_eer):
        rates_by_method["fric_eer"] = llsm.group_voiced_rates(
            cat["hnr"], cat["voiced"], cat["phones"], th_eer
        )
    if method == "fric_eer" and np.isnan(th_eer):
        log.warning("too few fricative frames: fall back to vowel_pct")
        method = "vowel_pct"
    th, rates = thresholds[method], rates_by_method[method]
    if np.isnan(th):
        logging.getLogger("nnsvs").warning(
            "no voiced vowel frames: V/UV is decided by harvest only"
        )
    return {
        "vuv_hnr_threshold": None if np.isnan(th) else th,
        "vuv_threshold_method": method,
        "thresholds": {k: None if np.isnan(v) else v for k, v in thresholds.items()},
        "voiced_rate_percent_by_method": rates_by_method,
        "vuv_auto_percentile": percentile,
        "voiced_rate_percent": rates,  # upper_vowel is before it is forced unvoiced
        "f0_range_margin": list(margin),
        # F0 - note (semitones); heavy tails are mostly octave errors of the wide range
        "f0_semitone_percentiles": {
            str(q): float(np.percentile(cat["semitones"], q))
            for q in (0.1, 1, 5, 50, 95, 99, 99.9)
            if len(cat["semitones"])
        },
        "num_utterances": len(stats),
    }


@hydra.main(config_path="conf/prepare_features", config_name="config")
def my_app(config: DictConfig) -> None:
    logger = getLogger(config.verbose)
    acoustic = config.acoustic
    if acoustic.feature_type != "llsm":
        logger.info("feature_type is not llsm: nothing to fit")
        return
    if (
        acoustic.get("vuv_hnr_threshold") != "auto"
        and acoustic.get("f0_range_margin") != "auto"
    ):
        logger.info("neither vuv_hnr_threshold nor f0_range_margin is auto: skip")
        return
    logger.info(OmegaConf.to_yaml(config))
    out_path = to_absolute_path(acoustic.llsm_fit_json)

    source = FileSourceDataset(make_llsm_source(config, fitting=True))
    with ProcessPoolExecutor(max_workers=config.max_workers) as executor:
        futures = [executor.submit(_fit_one, source, i) for i in range(len(source))]
        stats = [f.result() for f in tqdm(futures)]
    result = fit(
        stats,
        float(acoustic.get("vuv_auto_percentile", 99.5)),
        acoustic.get("vuv_threshold_method", "vowel_pct"),
        tuple(acoustic.get("f0_margin_percentile", (1, 99))),
    )
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("%s", json.dumps(result, indent=2))


def entry() -> None:
    my_app()  # pylint: disable=no-value-for-parameter


if __name__ == "__main__":
    my_app()  # pylint: disable=no-value-for-parameter
