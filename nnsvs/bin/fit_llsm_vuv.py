"""Fit llsm V/UV threshold and F0 search margin from the training utterances.

Takes the same config as ``prepare_features`` (``utt_list`` = training list) and
writes ``acoustic.llsm_fit_json``, which ``prepare_features`` reads for
``vuv_hnr_threshold: auto`` / ``f0_range_margin: auto``.
"""

import json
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
    result = llsm.fit_vuv_params(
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
