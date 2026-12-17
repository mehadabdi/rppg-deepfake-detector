import numpy as np
import pytest

from rppg import METHODS, bandpass, detect_artifacts, estimate, estimate_windowed

FPS = 30.0


def synthetic_rgb(bpm=72.0, seconds=30.0, fps=FPS, amplitude=0.004, noise=0.3, seed=0):
    """Skin-colored RGB trace with a pulse, slow illumination drift and sensor noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    base = np.array([150.0, 110.0, 90.0])
    pulse_signature = np.array([0.33, 0.77, 0.53])  # relative pulse strength in R, G, B
    pulse = np.sin(2 * np.pi * bpm / 60 * t)[:, None] * pulse_signature * amplitude
    drift = 0.02 * np.sin(2 * np.pi * 0.05 * t)[:, None]  # light slowly brightening/dimming
    rgb = base * (1 + drift + pulse) + rng.normal(0, noise, (len(t), 3))
    return rgb


@pytest.mark.parametrize("method", sorted(METHODS))
@pytest.mark.parametrize("bpm", [55.0, 72.0, 110.0])
def test_methods_recover_heart_rate(method, bpm):
    pulse = bandpass(METHODS[method](synthetic_rgb(bpm=bpm), FPS), FPS)
    assert abs(estimate(pulse, FPS).bpm - bpm) < 2.0


def test_methods_handle_missing_frames():
    rgb = synthetic_rgb()
    rgb[100:110] = np.nan
    for method in METHODS.values():
        assert np.isfinite(method(rgb, FPS)).all()


def test_bandpass_keeps_pulse_band_and_rejects_outside():
    t = np.arange(int(30 * FPS)) / FPS
    in_band = np.sin(2 * np.pi * 1.2 * t)
    too_slow = np.sin(2 * np.pi * 0.1 * t)
    too_fast = np.sin(2 * np.pi * 8.0 * t)
    assert np.std(bandpass(in_band, FPS)) > 0.9 * np.std(in_band)
    assert np.std(bandpass(too_slow, FPS)) < 0.1 * np.std(too_slow)
    assert np.std(bandpass(too_fast, FPS)) < 0.1 * np.std(too_fast)


def test_snr_higher_for_clean_signal():
    t = np.arange(int(20 * FPS)) / FPS
    rng = np.random.default_rng(1)
    clean = np.sin(2 * np.pi * 1.2 * t) + 0.1 * rng.normal(size=len(t))
    noisy = np.sin(2 * np.pi * 1.2 * t) + 2.0 * rng.normal(size=len(t))
    assert estimate(bandpass(clean, FPS), FPS).snr_db > estimate(bandpass(noisy, FPS), FPS).snr_db


def test_lighting_jump_is_flagged_but_pulse_is_not():
    lum = synthetic_rgb(seconds=30).mean(axis=1)
    assert not detect_artifacts(lum, None, FPS).any()

    lum[450:] *= 0.9  # auto-exposure drop at 15 s
    flags = detect_artifacts(lum, None, FPS)
    assert flags[450] and not flags[:400].any() and not flags[520:].any()


def test_head_movement_is_flagged():
    n = int(30 * FPS)
    boxes = np.tile([500.0, 200.0, 300.0, 300.0], (n, 1))
    boxes[600:, 0] += 40  # face shifts 40 px at 20 s
    flags = detect_artifacts(np.full(n, 100.0), boxes, FPS)
    assert flags[600] and not flags[:500].any()


def test_windowed_estimate_ignores_artifact_windows():
    t = np.arange(int(60 * FPS)) / FPS
    sig = np.sin(2 * np.pi * 1.0 * t)               # 60 bpm
    bad = (t > 20) & (t < 45)
    sig[bad] = np.sin(2 * np.pi * 2.0 * t[bad])      # 120 bpm during an "artifact"
    result = estimate_windowed(bandpass(sig, FPS), FPS, artifacts=bad)
    assert abs(result.median_bpm - 60) < 2
    assert result.n_clean > 0 and not result.clean.all()
