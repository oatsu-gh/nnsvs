"""Filters for numpy arrays, which do not need PyTorch."""

import numpy as np
from scipy import signal


def lowpass_filter(x: np.ndarray, fs: int, cutoff: float = 5, N: int = 5) -> np.ndarray:
    """Lowpass filter

    Args:
        x (np.ndarray): input signal
        fs (int): sampling rate
        cutoff (int): cutoff frequency

    Returns:
        np.ndarray: filtered signal

    """
    nyquist = fs // 2
    norm_cutoff = cutoff / nyquist
    Wn = norm_cutoff

    b, a = signal.butter(N, Wn, "lowpass")
    if len(x) <= max(len(a), len(b)) * (N // 2 + 1):
        # NOTE: input signal is too short
        return x

    # NOTE: use zero-phase filter
    y = signal.filtfilt(b, a, x)

    return y


def bandpass_filter(x: np.ndarray, sr: int, cutoff: float = 70) -> np.ndarray:
    """Band-pass filter

    Args:
        x (np.ndarray): input signal
        fs (int): sampling rate
        cutoff (int): cutoff frequency

    Returns:
        np.ndarray: filtered signal

    """
    nyquist = sr // 2
    norm_cutoff = cutoff / nyquist
    Wn = [norm_cutoff, 0.999]

    b, a = signal.butter(5, Wn, "bandpass")
    y = signal.filtfilt(b, a, x)

    return y
