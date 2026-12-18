"""Part 2 measures, computed from the traces that rppg.clips saves.

The protocol (docs/part2-protocol.md) asks three questions, each with its own
measures:

Q1 pulse detectability     SNR and peak ratio of the pulse band (0.7-3 Hz)
Q2 physiological           rate agreement and coherence between two parts of
   consistency             the region, their amplitude ratio, harmonic ratio,
                           and the RGB signature at the heart rate
Q3 temporal artifacts      color power above the pulse band (4 Hz up to 40% of
                           the frame rate), and its ratio between parts

Every measure is computed on a region set: a whole region plus, where possible,
two parts. The face set is (pooled face; forehead, cheeks), the background set
(both patches; left patch, right patch) and the frame set (whole frame; no
parts). Running one function on all three is what makes the background and
full-frame controls go through exactly the same steps as the face.
"""

from __future__ import annotations

import zlib
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import coherence, csd, detrend, find_peaks, periodogram

from .dsp import bandpass
from .methods import pos

PULSE_BAND = (0.7, 3.0)
NFFT = 4096
OVERLAP_LIMIT = 0.10      # a background patch touching the face in more frames than this is dropped
MAX_MISSING = 0.10        # a region may be missing (off the frame, face not yet found) in this share of frames
SHUFFLE_SEED = 20261217

# Clips are compared within three frame-rate groups. The flicker band runs from
# 4 Hz to 40% of the lowest rate in the group (15 fps reals, 24 fps generators);
# at 8 fps there is no room above the pulse band.
FLICKER_BANDS = {8: None, 16: (4.0, 6.0), 24: (4.0, 9.6)}

Q1 = ("snr", "peak_ratio")
Q2 = ("rate_gap", "coherence", "amp_ratio", "harmonic")
Q3 = ("flicker_g", "flicker_ratio")


def rate_group(fps: float) -> int:
    return 8 if fps < 12 else 16 if fps < 20 else 24


def normalized(x: np.ndarray) -> np.ndarray:
    """Relative change around the mean, with any linear drift removed."""
    x = np.asarray(x, dtype=float)
    return detrend(x / (x.mean() + 1e-9) - 1.0)


def spectrum(x: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Hann-window periodogram of the whole trace, zero-padded for a smooth peak."""
    return periodogram(x, fs=fps, window="hann", nfft=max(NFFT, len(x)), detrend=False)


def _in(f: np.ndarray, band: Tuple[float, float]) -> np.ndarray:
    return (f >= band[0]) & (f <= band[1])


def _near(f: np.ndarray, center: float, half_width: float) -> np.ndarray:
    return np.abs(f - center) <= half_width


def pulse(rgb: np.ndarray, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """POS signal, raw and limited to the pulse band."""
    raw = pos(rgb, fps)
    return raw, bandpass(raw, fps, *PULSE_BAND)


def peak_hz(f: np.ndarray, p: np.ndarray) -> float:
    band = _in(f, PULSE_BAND)
    return float(f[band][np.argmax(p[band])])


def snr_db(f: np.ndarray, p: np.ndarray) -> float:
    """de Haan & Jeanne (2013): power within 0.1 Hz of the peak and 0.2 Hz of its
    first harmonic, against the rest of the pulse band."""
    band = _in(f, PULSE_BAND)
    f, p = f[band], p[band]
    top = f[np.argmax(p)]
    near = _near(f, top, 0.1) | _near(f, 2 * top, 0.2)
    return float(10 * np.log10(p[near].sum() / (p[~near].sum() + 1e-30)))


def peak_ratio_db(f: np.ndarray, p: np.ndarray, gap: float = 0.5) -> float:
    """Highest pulse-band peak against the next highest one at least `gap` Hz away."""
    band = _in(f, PULSE_BAND)
    f, p = f[band], p[band]
    top = int(np.argmax(p))
    far = np.abs(f - f[top]) >= gap
    peaks = [i for i in find_peaks(p)[0] if far[i]]
    second = max(p[peaks]) if peaks else p[far].max()
    return float(10 * np.log10(p[top] / (second + 1e-30)))


def _power_near(f: np.ndarray, p: np.ndarray, center: float, half_width: float = 0.1) -> float:
    return float(p[_near(f, center, half_width)].sum())


def band_power(x: np.ndarray, fps: float, band: Tuple[float, float]) -> float:
    f, p = spectrum(normalized(x), fps)
    return float(p[_in(f, band)].sum() * (f[1] - f[0]))


def rgb_signature(rgb: np.ndarray, fps: float, hz: float) -> Tuple[float, float]:
    """log(R/G) and log(B/G) of the color change at the heart rate."""
    amp = []
    for channel in range(3):
        f, p = spectrum(normalized(rgb[:, channel]), fps)
        amp.append(np.sqrt(_power_near(f, p, hz)))
    return float(np.log(amp[0] / amp[1])), float(np.log(amp[2] / amp[1]))


def filled(x: np.ndarray) -> Optional[np.ndarray]:
    """The trace with missing frames interpolated over time, or None if too many are missing."""
    x = np.array(x, dtype=float)
    bad = np.isnan(x).any(axis=1)
    if bad.mean() > MAX_MISSING:
        return None
    if bad.any():
        idx = np.arange(len(x))
        for c in range(x.shape[1]):
            x[bad, c] = np.interp(idx[bad], idx[~bad], x[~bad, c])
    return x


def static(x: np.ndarray) -> bool:
    """No change over time at all (a flat letterbox, a frozen corner): nothing to measure."""
    return bool(np.ptp(x, axis=0).max() < 1e-6)


def set_measures(whole: np.ndarray, parts: Optional[Tuple[np.ndarray, np.ndarray]], fps: float) -> Dict[str, float]:
    """Q1-Q3 measures for one region set (whole region and, optionally, two parts).
    A region that never changes gets no measures; anything undefined comes back as NaN."""
    if static(whole):
        return {}
    if parts is not None and any(static(part) for part in parts):
        parts = None
    out = _set_measures(whole, parts, fps)
    return {k: (float(v) if np.isfinite(v) else np.nan) for k, v in out.items()}


def _set_measures(whole: np.ndarray, parts: Optional[Tuple[np.ndarray, np.ndarray]], fps: float) -> Dict[str, float]:
    raw, filtered = pulse(whole, fps)
    f, p = spectrum(filtered, fps)
    hz = peak_hz(f, p)
    out = {"snr": snr_db(f, p), "peak_ratio": peak_ratio_db(f, p), "hr_bpm": 60 * hz}

    if 2 * hz < 0.4 * fps:
        fr, pr = spectrum(detrend(raw), fps)
        out["harmonic"] = 10 * np.log10(_power_near(fr, pr, 2 * hz) / (_power_near(fr, pr, hz) + 1e-30))
    else:
        out["harmonic"] = np.nan
    out["rgb_rg"], out["rgb_bg"] = rgb_signature(whole, fps, hz)

    flicker = FLICKER_BANDS[rate_group(fps)]
    if flicker:
        out["flicker_r"], out["flicker_g"], out["flicker_b"] = (
            np.log10(band_power(whole[:, c], fps, flicker) + 1e-30) for c in range(3))

    if parts is not None:
        a, b = (pulse(part, fps)[1] for part in parts)
        fa, pa = spectrum(a, fps)
        fb, pb = spectrum(b, fps)
        out["rate_gap"] = 60 * abs(peak_hz(fa, pa) - peak_hz(fb, pb))
        nperseg = int(round(2 * fps))
        fc, cxy = coherence(a, b, fs=fps, nperseg=nperseg, noverlap=nperseg // 2, nfft=NFFT)
        _, pxy = csd(a, b, fs=fps, nperseg=nperseg, noverlap=nperseg // 2, nfft=NFFT)
        at = int(np.argmin(np.abs(fc - hz)))
        out["coherence"], out["phase"] = float(cxy[at]), float(abs(np.angle(pxy[at])))
        out["amp_ratio"] = float(np.log(b.std() / (a.std() + 1e-30)))
        if flicker:
            out["flicker_ratio"] = float(np.log10(band_power(parts[1][:, 1], fps, flicker)
                                                  / (band_power(parts[0][:, 1], fps, flicker) + 1e-30)))
    return out


def _pooled(t, names) -> np.ndarray:
    """Pixel-weighted mean of landmark regions, frame by frame (NaN where all are empty)."""
    from .landmarks import LANDMARK_REGIONS

    idx = [LANDMARK_REGIONS.index(n) for n in names]
    values = np.stack([t[n] for n in names], axis=1)
    w = np.where(np.isnan(values).any(axis=2), 0.0, t["counts"][:, idx])
    total = w.sum(axis=1)
    pooled = (np.nan_to_num(values) * w[..., None]).sum(axis=1) / np.maximum(total, 1)[:, None]
    pooled[total == 0] = np.nan
    return pooled


def region_sets(t) -> Dict[str, Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray]]]]:
    """Face, background and frame sets, each as (whole, parts or None), with gaps filled.
    Raises if the face itself is missing too often to measure."""
    face = filled(t["face"])
    if face is None:
        raise ValueError("face regions missing in too many frames")
    forehead, cheeks = filled(t["forehead"]), filled(_pooled(t, ["left_cheek", "right_cheek"]))
    sets = {"face": (face, (forehead, cheeks) if forehead is not None and cheeks is not None else None),
            "frame": (filled(t["frame"]), None)}
    usable = [name for name, frac in zip(("background_left", "background_right"), t["bg_overlap"].mean(axis=0))
              if frac <= OVERLAP_LIMIT and filled(t[name]) is not None]
    if len(usable) == 2:
        left, right = filled(t["background_left"]), filled(t["background_right"])
        sets["background"] = ((left + right) / 2, (left, right))
    elif usable:
        sets["background"] = (filled(t[usable[0]]), None)
    return sets


def shuffle_order(name: str, n: int) -> np.ndarray:
    """The random frame order for a clip's shuffle control, seeded by the clip's name."""
    return np.random.default_rng([SHUFFLE_SEED, zlib.crc32(name.encode())]).permutation(n)


def shuffled(t, name: str):
    """The same traces in a random frame order, so all timing is gone."""
    order = shuffle_order(name, len(t["face"]))
    return {k: (v[order] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(order) else v)
            for k, v in t.items()}


def clip_measures(t, name: str) -> Dict[str, float]:
    """All measures for one clip: face, background and frame sets, the shuffled face,
    and the plain format variables the format-only baseline uses."""
    t = {k: t[k] for k in t}
    if len(t["face"]) < (1 - MAX_MISSING) * int(t["n_frames"]):
        raise ValueError("face found in too few frames")
    fps = float(t["fps"])
    out: Dict[str, float] = {"fps": fps, "rate_group": rate_group(fps)}
    for set_name, (whole, parts) in region_sets(t).items():
        if whole is not None:
            out.update({f"{set_name}_{k}": v for k, v in set_measures(whole, parts, fps).items()})
    whole, parts = region_sets(shuffled(t, name))["face"]
    out.update({f"shuffled_{k}": v for k, v in set_measures(whole, parts, fps).items()})
    if "face_flicker_g" in out and "background_flicker_g" in out:
        out["face_flicker_vs_bg"] = out["face_flicker_g"] - out["background_flicker_g"]

    boxes = t["boxes"]
    centers = boxes[:, :2] + boxes[:, 2:] / 2
    out.update(width=float(t["frame_size"][0]), height=float(t["frame_size"][1]),
               face_pixels=float(np.median(t["counts"].sum(axis=1))),
               brightness=float(np.nanmean(t["face"])),
               motion=float(np.linalg.norm(centers.std(axis=0)) / np.median(boxes[:, 2])),
               found=float(np.mean(t["found"])))
    return out
