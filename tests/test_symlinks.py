"""git 管理下の symlink が切れていない (dangling でない) ことを確認する。"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tracked_symlinks() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-s"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [x.split("\t", 1)[1] for x in out.splitlines() if x.startswith("120000")]


def test_symlinks_exist() -> None:
    assert _tracked_symlinks()


def test_no_dangling_symlinks() -> None:
    links = [ROOT / p for p in _tracked_symlinks()]
    assert all(p.is_symlink() for p in links), "core.symlinks が無効の可能性"
    assert not [str(p) for p in links if not p.exists()]
