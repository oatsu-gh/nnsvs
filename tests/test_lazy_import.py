import subprocess
import sys


def test_llsm_does_not_import_torch() -> None:
    # used by kuresampler2, which runs without PyTorch
    code = (
        "import sys, nnsvs.llsm; assert 'torch' not in sys.modules;"
        "import nnsvs; assert nnsvs.util.init_seed and 'torch' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
