"""Windows 対応のためシンボリックリンクをコピーに置き換えた。コピーが元と同一であることを確認する。"""

import filecmp
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# (コピー, コピー元)
COPIES = [
    ("docs/notebooks/Demos.ipynb", "notebooks/Demos.ipynb"),
    (
        "nnsvs/bin/conf/prepare_static_features/acoustic",
        "nnsvs/bin/conf/prepare_features/acoustic",
    ),
    (
        "recipes/_common/conf/jp_dev_48k_nodyn/prepare_static_features",
        "recipes/_common/conf/jp_dev_48k_nodyn/prepare_features",
    ),
    (
        "recipes/_common/conf/jp_dev_48k_nodyn/train_acoustic/data/myconfig.yaml",
        "recipes/_common/conf/jp_dev_48k_nodyn/train_acoustic/data/world.yaml",
    ),
    (
        "recipes/_common/conf/zh_dev_48k_nodyn/prepare_features",
        "recipes/_common/conf/jp_dev_48k_nodyn/prepare_features",
    ),
    (
        "recipes/_common/conf/zh_dev_48k_nodyn/prepare_static_features",
        "recipes/_common/conf/jp_dev_48k_nodyn/prepare_features",
    ),
    (
        "recipes/_common/conf/zh_dev_48k_nodyn/train_parallel_wavegan",
        "recipes/_common/conf/jp_dev_48k_nodyn/train_parallel_wavegan",
    ),
    (
        "recipes/_common/conf/zh_dev_48k_nodyn/train_postfilter",
        "recipes/_common/conf/jp_dev_48k_nodyn/train_postfilter",
    ),
    (
        "recipes/_common/conf/zh_dev_48k_nodyn/train_sifigan",
        "recipes/_common/conf/jp_dev_48k_nodyn/train_sifigan",
    ),
    (
        "recipes/_common/conf/zh_dev_48k_nodyn/train_usfgan",
        "recipes/_common/conf/jp_dev_48k_nodyn/train_usfgan",
    ),
    (
        "recipes/_common/spsvs/clean_checkpoint_state.py",
        "recipes/_common/clean_checkpoint_state.py",
    ),
    (
        "recipes/_common/spsvs/scaler_joblib2npy.py",
        "recipes/_common/scaler_joblib2npy.py",
    ),
    (
        "recipes/_common/spsvs/scaler_joblib2npy_voc.py",
        "recipes/_common/scaler_joblib2npy_voc.py",
    ),
    (
        "recipes/amaboshi_cipher_utagoe_db/dev-48k-world/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    ("recipes/jsut-song/dev-48k-world/conf", "recipes/_common/conf/jp_dev_48k_nodyn"),
    (
        "recipes/kiritan_singing/dev-48k-world/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/dev-48k-melf0/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/dev-48k-world/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel-diffsinger-compat/README.md",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/README.md",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel-diffsinger-compat/anasyn_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/anasyn_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel-diffsinger-compat/conf",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/conf",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel-diffsinger-compat/run.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/run.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel-diffsinger-compat/synthesis_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/synthesis_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel/README.md",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/README.md",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel/anasyn_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/anasyn_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel/conf",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/conf",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel/run.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/run.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel/synthesis_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/synthesis_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-mel/train_usfgan.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/train_usfgan.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-diffvib/README.md",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/README.md",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-diffvib/anasyn_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/anasyn_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-diffvib/conf",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/conf",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-diffvib/run.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/run.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-diffvib/synthesis_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/synthesis_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-sinevib/README.md",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/README.md",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-sinevib/anasyn_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/anasyn_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-sinevib/conf",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/conf",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-sinevib/run.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/run.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world-sinevib/synthesis_icassp2023.sh",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/synthesis_icassp2023.sh",
    ),
    (
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/conf/prepare_static_features/acoustic",
        "recipes/namine_ritsu_utagoe_db/icassp2023-24k-world/conf/prepare_features/acoustic",
    ),
    (
        "recipes/natsume_singing/dev-48k-world/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    ("recipes/nit-song070/dev-48k-llsm/conf", "recipes/_common/conf/jp_dev_48k_nodyn"),
    ("recipes/nit-song070/dev-48k-world/conf", "recipes/_common/conf/jp_dev_48k_nodyn"),
    (
        "recipes/nit-song070/test-48k-llsm/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    (
        "recipes/nit-song070/test-48k-melf0/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    (
        "recipes/nit-song070/test-48k-world/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    (
        "recipes/ofuton_p_utagoe_db/dev-48k-world/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    (
        "recipes/oniku_kurumi_utagoe_db/dev-48k-world/conf",
        "recipes/_common/conf/jp_dev_48k_nodyn",
    ),
    ("recipes/opencpop/dev-48k-melf0/conf", "recipes/_common/conf/zh_dev_48k_nodyn"),
    ("recipes/opencpop/dev-48k-world/conf", "recipes/_common/conf/zh_dev_48k_nodyn"),
    ("recipes/pjs/dev-48k-world/conf", "recipes/_common/conf/jp_dev_48k_nodyn"),
]


def _assert_same(a: Path, b: Path) -> None:
    if a.is_file():
        assert b.is_file(), b
        assert filecmp.cmp(a, b, shallow=False), f"{a} != {b}"
        return
    assert a.is_dir() and b.is_dir(), (a, b)
    cmp = filecmp.dircmp(a, b)
    assert not cmp.left_only, (a, cmp.left_only)
    assert not cmp.right_only, (b, cmp.right_only)
    for name in cmp.common:
        _assert_same(a / name, b / name)


@pytest.mark.parametrize(("copy", "src"), COPIES)
def test_copy_is_identical(copy: str, src: str) -> None:
    _assert_same(ROOT / copy, ROOT / src)


def test_no_symlinks_tracked() -> None:
    out = subprocess.run(
        ["git", "ls-files", "-s"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    assert not [x for x in out.splitlines() if x.startswith("120000")]
