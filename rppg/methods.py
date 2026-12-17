"""rPPG methods: turn per-frame mean skin RGB into a pulse signal.

All functions take an (N, 3) array of mean R, G, B values (one row per frame)
and the frame rate, and return a 1-D pulse signal of length N. The output is
not band-limited; filter it with `rppg.dsp.bandpass` before estimating heart rate.

References
----------
GREEN: Verkruysse, Svaasand & Nelson, "Remote plethysmographic imaging using
       ambient light", Optics Express, 2008.
CHROM: de Haan & Jeanne, "Robust pulse rate from chrominance-based rPPG",
       IEEE TBME, 2013.
POS:   Wang, den Brinker, Stuijk & de Haan, "Algorithmic principles of remote
       PPG", IEEE TBME, 2017.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from .dsp import bandpass

_EPS = 1e-9


def _clean(rgb: np.ndarray) -> np.ndarray:
    """Fill missing frames (NaN rows) with the per-channel mean."""
    rgb = np.asarray(rgb, dtype=float)
    if np.isnan(rgb).any():
        col_means = np.nanmean(rgb, axis=0)
        rgb = np.where(np.isnan(rgb), col_means, rgb)
    return rgb


def _window_len(fps: float, win_sec: float) -> int:
    n = int(round(win_sec * fps))
    return n + (n % 2)  # even length so half-window steps line up


def green(rgb: np.ndarray, fps: float) -> np.ndarray:
    """Normalized green channel. Simplest baseline: hemoglobin absorbs green most strongly."""
    g = _clean(rgb)[:, 1]
    return g / (g.mean() + _EPS) - 1.0


def chrom(rgb: np.ndarray, fps: float, win_sec: float = 1.6) -> np.ndarray:
    """Chrominance method: two color-difference signals that cancel specular reflection."""
    rgb = _clean(rgb)
    n, l = len(rgb), _window_len(fps, win_sec)
    if n < l:
        raise ValueError(f"need at least {l} frames, got {n}")
    out = np.zeros(n)
    hann = np.hanning(l)
    for start in range(0, n - l + 1, l // 2):
        c = rgb[start:start + l]
        cn = c / (c.mean(axis=0) + _EPS)
        x = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        xf, yf = bandpass(x, fps), bandpass(y, fps)
        alpha = xf.std() / (yf.std() + _EPS)
        out[start:start + l] += (xf - alpha * yf) * hann
    return out


def pos(rgb: np.ndarray, fps: float, win_sec: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin: project normalized RGB onto a plane that removes
    the skin-tone direction, then combine the two projections with adaptive tuning."""
    rgb = _clean(rgb)
    n, l = len(rgb), _window_len(fps, win_sec)
    if n < l:
        raise ValueError(f"need at least {l} frames, got {n}")
    projection = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    out = np.zeros(n)
    for t in range(n - l + 1):
        c = rgb[t:t + l].T
        cn = c / (c.mean(axis=1, keepdims=True) + _EPS)  # temporal normalization
        s = projection @ cn
        h = s[0] + (s[0].std() / (s[1].std() + _EPS)) * s[1]
        out[t:t + l] += h - h.mean()  # overlap-add
    return out


METHODS: Dict[str, Callable[..., np.ndarray]] = {"green": green, "chrom": chrom, "pos": pos}
