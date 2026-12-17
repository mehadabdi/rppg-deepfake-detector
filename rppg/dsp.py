"""Filtering and heart-rate estimation for rPPG signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, filtfilt, welch

LOW_HZ, HIGH_HZ = 0.7, 4.0  # 42-240 bpm


def bandpass(sig: np.ndarray, fps: float, low: float = LOW_HZ, high: float = HIGH_HZ,
             order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth band-pass."""
    nyq = fps / 2.0
    b, a = butter(order, [low / nyq, min(high / nyq, 0.99)], btype="band")
    return filtfilt(b, a, np.asarray(sig, dtype=float))


@dataclass
class HeartRate:
    bpm: float
    snr_db: float
    freqs: np.ndarray  # Hz, restricted to the pulse band
    power: np.ndarray


def estimate(sig: np.ndarray, fps: float, nfft: int = 8192) -> HeartRate:
    """Heart rate from the strongest spectral peak in the pulse band.

    SNR follows de Haan & Jeanne (2013): power within +-0.1 Hz of the peak and
    +-0.2 Hz of its first harmonic, relative to the rest of the band, in dB.
    """
    sig = np.asarray(sig, dtype=float)
    nperseg = min(len(sig), int(fps * 10))
    f, pxx = welch(sig, fs=fps, nperseg=nperseg, nfft=max(nfft, nperseg))
    band = (f >= LOW_HZ) & (f <= HIGH_HZ)
    f, pxx = f[band], pxx[band]
    peak = f[np.argmax(pxx)]
    near = (np.abs(f - peak) <= 0.1) | (np.abs(f - 2 * peak) <= 0.2)
    snr = 10 * np.log10(pxx[near].sum() / (pxx[~near].sum() + 1e-12))
    return HeartRate(bpm=float(peak * 60), snr_db=float(snr), freqs=f, power=pxx)


@dataclass
class WindowedHeartRate:
    times: np.ndarray   # window centers, seconds
    bpm: np.ndarray
    snr_db: np.ndarray
    clean: np.ndarray   # True where the window has no motion/lighting artifact
    median_bpm: float   # median over clean windows (all windows if too few are clean)
    n_clean: int


def estimate_windowed(sig: np.ndarray, fps: float, win_sec: float = 10.0, step_sec: float = 1.0,
                      artifacts: Optional[np.ndarray] = None,
                      min_clean: int = 3) -> WindowedHeartRate:
    """Heart rate in sliding windows, then the median over windows without artifacts.

    A single spectrum over the whole video gets dragged around by a few bad
    seconds (head movement, auto-exposure jumps). Estimating per window and
    dropping the windows that contain an artifact is far more robust.
    """
    sig = np.asarray(sig, dtype=float)
    win, step = int(win_sec * fps), max(1, int(step_sec * fps))
    if len(sig) < win:
        hr = estimate(sig, fps)
        return WindowedHeartRate(np.array([len(sig) / fps / 2]), np.array([hr.bpm]),
                                 np.array([hr.snr_db]), np.array([True]), hr.bpm, 1)
    if artifacts is None:
        artifacts = np.zeros(len(sig), dtype=bool)

    times, bpms, snrs, clean = [], [], [], []
    for start in range(0, len(sig) - win + 1, step):
        hr = estimate(sig[start:start + win], fps)
        times.append((start + win / 2) / fps)
        bpms.append(hr.bpm)
        snrs.append(hr.snr_db)
        clean.append(not artifacts[start:start + win].any())

    bpms, clean = np.array(bpms), np.array(clean)
    n_clean = int(clean.sum())
    median = float(np.median(bpms[clean] if n_clean >= min_clean else bpms))
    return WindowedHeartRate(np.array(times), bpms, np.array(snrs), clean, median, n_clean)


def detect_artifacts(luminance: np.ndarray, boxes: Optional[np.ndarray], fps: float,
                     jump_frac: float = 0.02, motion_frac: float = 0.03,
                     span_sec: float = 0.5, pad_sec: float = 1.0) -> np.ndarray:
    """Flag frames affected by lighting jumps or head movement.

    luminance: mean brightness of the skin regions per frame.
    boxes: (N, 4) tracked face boxes (x, y, w, h), or None for a fixed box.

    The pulse changes skin brightness by well under 1%, so a step of more than
    `jump_frac` between the `span_sec` before and after a frame is a lighting
    change (usually camera auto-exposure), not physiology. Movement is flagged
    when the face center shifts by more than `motion_frac` of the face width
    within `span_sec`. Flags are widened by `pad_sec` on each side.
    """
    lum = np.asarray(luminance, dtype=float)
    n = len(lum)
    flags = np.zeros(n, dtype=bool)
    lag = max(1, int(span_sec * fps))

    if n > 2 * lag:
        csum = np.concatenate([[0.0], np.cumsum(lum)])
        i = np.arange(lag, n - lag + 1)
        before = (csum[i] - csum[i - lag]) / lag
        after = (csum[i + lag] - csum[i]) / lag
        step = np.zeros(n)
        step[i] = np.abs(after - before) / (np.abs(before) + 1e-9)
        flags |= step > jump_frac

    if boxes is not None and len(boxes) == n and n > lag:
        centers = boxes[:, :2] + boxes[:, 2:] / 2
        shift = np.zeros(n)
        shift[lag:] = np.linalg.norm(centers[lag:] - centers[:-lag], axis=1)
        flags |= shift > motion_frac * np.median(boxes[:, 2])

    pad = int(pad_sec * fps)
    if pad and flags.any():
        flags = np.convolve(flags.astype(int), np.ones(2 * pad + 1, dtype=int), mode="same") > 0
    return flags
