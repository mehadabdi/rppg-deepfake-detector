"""Per-video features for real-vs-fake analysis.

Every feature comes from the mean color of a skin region over time (one RGB
trace per region). Two families, kept separate so their contributions can be
measured independently:

pulse        physiology: how strong the pulse is in each region (amplitude,
             SNR) and whether regions agree with each other (correlation and
             spectral coherence of their pulse waveforms near the heart rate).
color noise  temporal color variation above the pulse band (> 4 Hz). Not
             physiological, but frame-by-frame face synthesis tends to add it.

Both families are also measured relative to the forehead of the same face.
FaceForensics++ face swaps (Deepfakes) replace the inner face but mostly leave
the upper forehead from the original video, and NeuralTextures re-renders only
the lower face, so the forehead works as a within-face reference. Comparing
each region with it cancels much of the variation between people, cameras and
lighting that swamps the raw values.

Features are computed for whichever regions the traces contain, so the same
code handles the three face-box regions and the seven landmark regions.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import coherence, detrend, welch

from .dsp import HIGH_HZ, LOW_HZ, bandpass, estimate
from .methods import METHODS
from .video import Traces

REFERENCE = "forehead"
SHORT = {"forehead": "fh", "left_cheek": "lc", "right_cheek": "rc",
         "upper_lip": "ul", "left_mouth": "lm", "right_mouth": "rm", "chin": "ch",
         "upper_face": "uf", "lower_face": "lf"}

# Regions that also get a per-channel breakdown of their color noise. The
# breakdown is compared with the forehead for the pooled cheeks and lower face.
NOISE_DETAIL = ["forehead", "left_cheek", "right_cheek", "upper_face", "lower_face"]
NOISE_DETAIL_VS_FOREHEAD = ["cheeks", "lower_face"]
NOISE_BANDS = ((4.0, 6.0), (6.0, 8.0), (8.0, None))   # Hz; None = up to Nyquist
CHANNELS = "rgb"
AGREEMENT_PAIRS = [("left_cheek", "right_cheek"), ("upper_face", "lower_face")]

FAMILIES = {"pulse": ("pulse_", "corr_", "coh_"), "color noise": ("noise_",)}
GLOBAL_SNR = ["global_snr"]   # whole-face pulse SNR: the usual "does it have a heartbeat" score


def feature_columns(columns, *families: str) -> List[str]:
    """Names in `columns` that belong to the given feature families, in order."""
    prefixes = tuple(p for fam in families for p in FAMILIES[fam])
    return [c for c in columns if c.startswith(prefixes)]


def _normalized(x: np.ndarray) -> np.ndarray:
    """Relative intensity change: divide by the mean, remove slow drift."""
    x = np.asarray(x, dtype=float)
    mean = np.nanmean(x)
    x = np.where(np.isfinite(x), x, mean) / (mean + 1e-9)
    return detrend(x)


def _psd(x: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    return welch(x, fs=fps, nperseg=min(len(x), int(fps * 4)))


def _band_power(f: np.ndarray, pxx: np.ndarray, lo: float, hi: Optional[float] = None) -> float:
    sel = f > lo if hi is None else (f > lo) & (f <= hi)
    return float(pxx[sel].sum() * (f[1] - f[0]))


def _log(v: float) -> float:
    return float(np.log(v + 1e-14))


def window_jitter(x: np.ndarray, fps: float, win_sec: float = 2.0) -> float:
    """Median over 2 s windows of the frame-to-frame change. Robust to a few bad
    stretches (a head turn, a hand in front of the face)."""
    w = max(int(win_sec * fps), 3)
    starts = range(0, max(len(x) - w, 0) + 1, max(w // 2, 1))
    return float(np.median([np.std(np.diff(x[i:i + w])) for i in starts]))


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


def region_features(rgb: np.ndarray, fps: float, method: str = "pos",
                    detail: bool = False) -> Tuple[np.ndarray, Dict[str, float]]:
    """Pulse signal and per-region features (log scale, so ratios become differences)."""
    raw = METHODS[method](rgb, fps)
    pulse = bandpass(raw, fps)
    green = _normalized(rgb[:, 1])
    fg, pg = _psd(green, fps)
    fr, pr = _psd(raw, fps)
    feats = {
        "pulse_amp": _log(np.std(pulse)),
        "pulse_snr": estimate(pulse, fps).snr_db,
        "noise_hf": _log(_band_power(fg, pg, HIGH_HZ)),
        "noise_jit": _log(np.std(np.diff(green))),
        # color noise left after POS/CHROM remove brightness changes, relative to the pulse band
        "noise_chroma": _log(_band_power(fr, pr, HIGH_HZ) / (_band_power(fr, pr, LOW_HZ, HIGH_HZ) + 1e-14)),
    }
    if detail:
        for i, c in enumerate(CHANNELS):
            x = _normalized(rgb[:, i])
            f, pxx = _psd(x, fps)
            for lo, hi in NOISE_BANDS:
                feats[f"noise_b{lo:g}_{c}"] = _log(_band_power(f, pxx, lo, hi))
            feats[f"noise_wjit_{c}"] = _log(window_jitter(x, fps))
    return pulse, feats


def video_features(traces: Traces, method: str = "pos",
                   seconds: Optional[float] = None) -> Dict[str, float]:
    """Feature dictionary for one video. `seconds` crops to a fixed duration first,
    which removes video length as a confound (manipulated clips can be shorter)."""
    if seconds is not None:
        traces = crop(traces, seconds)
    fps = traces.fps
    regions = [r for r in SHORT if r in traces.rgb]
    if REFERENCE not in regions:
        raise ValueError(f"traces need a {REFERENCE!r} region")

    pulses, per_region = {}, {}
    for r in regions:
        pulses[r], per_region[r] = region_features(traces.rgb[r], fps, method, detail=r in NOISE_DETAIL)
    feats: Dict[str, float] = {}
    for r in regions:
        feats.update({f"{name}_{SHORT[r]}": v for name, v in per_region[r].items()})

    # within-face: each region relative to the forehead (log ratio; dB difference for SNR)
    if "left_cheek" in per_region and "right_cheek" in per_region:
        lc, rc = per_region["left_cheek"], per_region["right_cheek"]
        per_region["cheeks"] = {k: (lc[k] + rc[k]) / 2 for k in lc}
    ref = per_region[REFERENCE]
    for r, values in per_region.items():
        if r == REFERENCE:
            continue
        k = SHORT.get(r, r)
        for name, v in values.items():
            is_detail = name.startswith(("noise_b", "noise_wjit"))
            if name in ref and (not is_detail or r in NOISE_DETAIL_VS_FOREHEAD):
                feats[f"{name}_{k}_vs_fh"] = v - ref[name]

    # agreement between regions, measured around the heart rate
    whole = estimate(bandpass(METHODS[method](traces.rgb["combined"], fps), fps), fps) \
        if "combined" in traces.rgb else None
    rate = estimate(pulses["upper_face"], fps) if "upper_face" in pulses else whole
    if rate is None:
        raise ValueError("traces need a 'combined' or 'upper_face' region")
    pairs = [(REFERENCE, r) for r in regions if r != REFERENCE]
    pairs += [(a, b) for a, b in AGREEMENT_PAIRS if a in pulses and b in pulses]
    for a, b in pairs:
        name = f"{SHORT[a]}_{SHORT[b]}"
        feats[f"corr_{name}"] = float(np.corrcoef(pulses[a], pulses[b])[0, 1])
        feats[f"coh_{name}"] = band_coherence(pulses[a], pulses[b], fps, rate.bpm / 60)

    # baseline and bookkeeping, not part of either family
    if whole is not None:
        feats["global_snr"] = whole.snr_db
        feats["bpm"] = whole.bpm
    feats["seconds"] = len(pulses[REFERENCE]) / fps
    return feats
