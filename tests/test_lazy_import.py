import subprocess
import sys


def test_llsm_does_not_import_torch() -> None:
    # used by kuresampler2, which runs without PyTorch
    code = (
        "import sys, nnsvs.llsm; assert 'torch' not in sys.modules;"
        "import nnsvs; assert nnsvs.util.init_seed and 'torch' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_soft_vuv_does_not_import_torch() -> None:
    # used by kuresampler3, which estimates FCPE's F0 with ONNX Runtime
    code = "import sys, nnsvs.soft_vuv; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_filters_are_available_from_dsp_and_pitch() -> None:
    from nnsvs import dsp, filters, pitch

    assert dsp.lowpass_filter is pitch.lowpass_filter is filters.lowpass_filter
    assert dsp.bandpass_filter is filters.bandpass_filter
