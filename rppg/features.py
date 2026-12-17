"""Per-video features for real-vs-fake analysis.

Two groups, kept separate so their contributions can be measured independently:

pulse    physiology: how strong the pulse is in each skin region and whether
         the regions agree with each other (same rate, correlated waveforms,
         spectral coherence). In a real face every region is driven by the same
         heartbeat, so they should agree.
flicker  temporal color noise above the pulse band. Not physiological, but
         frame-by-frame face synthesis tends to add it.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Optional

import numpy as np
from scipy.signal import coherence, detrend, welch

from .dsp import HIGH_HZ, LOW_HZ, bandpass, detect_artifacts, estimate
from .methods import METHODS
from .video import REGIONS, Traces

SKIN = list(REGIONS)                 # forehead, left_cheek, right_cheek
PAIRS = list(combinations(SKIN, 2))
_SHORT = {"forehead": "fh", "left_cheek": "lc", "right_cheek": "rc", "combined": "all"}


def _pair_name(a: str, b: str) -> str:
    return f"{_SHORT[a]}_{_SHORT[b]}"


def flicker_ratio(rgb: np.ndarray, fps: float) -> float:
    """Share of temporal color variance above the pulse band (4 Hz to Nyquist)."""
    g = np.asarray(rgb, dtype=float)[:, 1]
    g = detrend(g / (g.mean() + 1e-9))
    f, pxx = welch(g, fs=fps, nperseg=min(len(g), int(fps * 4)))
    above = pxx[f > HIGH_HZ].sum()
    return float(above / (pxx[f >= LOW_HZ].sum() + 1e-12))


def band_coherence(a: np.ndarray, b: np.ndarray, fps: float, center_hz: float,
                   halfwidth: float = 0.15) -> float:
    """Magnitude-squared coherence between two pulse signals around the heart rate."""
    f, cxy = coherence(a, b, fs=fps, nperseg=min(len(a), int(fps * 4)))
    sel = np.abs(f - center_hz) <= halfwidth
    if not sel.any():
        sel = (f >= LOW_HZ) & (f <= HIGH_HZ)
    return float(cxy[sel].mean())


def crop(traces: Traces, seconds: float) -> Traces:
    """First `seconds` of a recording, so every video is compared over the same duration."""
    n = int(round(seconds * traces.fps))
    return Traces(fps=traces.fps, rgb={k: v[:n] for k, v in traces.rgb.items()},
                  boxes=None if traces.boxes is None else traces.boxes[:n],
                  n_frames=min(n, traces.n_frames), n_missed=traces.n_missed)


def video_features(traces: Traces, method: str = "pos",
                   seconds: Optional[float] = None) -> Dict[str, float]:
    """Feature dictionary for one video. `seconds` crops to a fixed duration first,
    which removes video length as a confound (manipulated clips can be shorter)."""
    if seconds is not None:
        traces = crop(traces, seconds)
    fps = traces.fps
    pulses = {r: bandpass(METHODS[method](traces.rgb[r], fps), fps) for r in SKIN + ["combined"]}
    hr = {r: estimate(p, fps) for r, p in pulses.items()}
    feats: Dict[str, float] = {}

    # pulse strength per region
    for r in SKIN + ["combined"]:
        feats[f"snr_{_SHORT[r]}"] = hr[r].snr_db
        feats[f"amp_{_SHORT[r]}"] = float(np.std(pulses[r]))
    cheek_amp = (feats["amp_lc"] + feats["amp_rc"]) / 2
    feats["amp_ratio_fh_cheeks"] = float(feats["amp_fh"] / (cheek_amp + 1e-12))
    feats["snr_diff_fh_cheeks"] = float(feats["snr_fh"] - (feats["snr_lc"] + feats["snr_rc"]) / 2)

    # agreement between regions
    center = hr["combined"].bpm / 60
    bpms = np.array([hr[r].bpm for r in SKIN])
    feats["bpm_spread"] = float(bpms.max() - bpms.min())
    feats["bpm_dev_fh_cheeks"] = float(abs(hr["forehead"].bpm - (hr["left_cheek"].bpm + hr["right_cheek"].bpm) / 2))
    for a, b in PAIRS:
        name = _pair_name(a, b)
        feats[f"corr_{name}"] = float(np.corrcoef(pulses[a], pulses[b])[0, 1])
        feats[f"coh_{name}"] = band_coherence(pulses[a], pulses[b], fps, center)
    feats["corr_fh_cheeks"] = (feats["corr_fh_lc"] + feats["corr_fh_rc"]) / 2
    feats["coh_fh_cheeks"] = (feats["coh_fh_lc"] + feats["coh_fh_rc"]) / 2

    # temporal flicker (non-physiological)
    for r in SKIN:
        feats[f"flicker_{_SHORT[r]}"] = flicker_ratio(traces.rgb[r], fps)

    # bookkeeping, not used as features
    feats["bpm"] = hr["combined"].bpm
    feats["seconds"] = len(pulses["combined"]) / fps
    feats["artifact_frac"] = float(detect_artifacts(traces.luminance, traces.boxes, fps).mean())
    return feats


PULSE_FEATURES = [
    "snr_fh", "snr_lc", "snr_rc", "snr_all",
    "amp_fh", "amp_lc", "amp_rc", "amp_all", "amp_ratio_fh_cheeks", "snr_diff_fh_cheeks",
    "bpm_spread", "bpm_dev_fh_cheeks",
    "corr_fh_lc", "corr_fh_rc", "corr_lc_rc", "corr_fh_cheeks",
    "coh_fh_lc", "coh_fh_rc", "coh_lc_rc", "coh_fh_cheeks",
]
GLOBAL_SNR_FEATURES = ["snr_all"]
FLICKER_FEATURES = ["flicker_fh", "flicker_lc", "flicker_rc"]
