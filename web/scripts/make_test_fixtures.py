"""Expected values for the web tests, computed by the research code itself.

The browser runs its own TypeScript copy of the pulse pipeline. These fixtures
pin that copy to the Python it was ported from: same filter coefficients, same
POS output, same spectrum, same heart rate and SNR, same skin regions. Every
input is synthetic, so nothing from a dataset ends up in the repo.

    python web/scripts/make_test_fixtures.py     # from the repo root
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from rppg.clips import background_rects, overlaps
from rppg.landmarks import region_rects
from rppg.methods import pos
from rppg.part2 import PULSE_BAND, peak_hz, pulse, snr_db, spectrum

OUT = ROOT / "web/test/fixtures/pulse.json"
rng = np.random.default_rng(20261219)


def skin_trace(n: int, fps: float, bpm: float, strength: float) -> np.ndarray:
    """Mean skin RGB with a pulse, sensor noise, a shared brightness wobble and drift."""
    t = np.arange(n) / fps
    wave = np.sin(2 * np.pi * bpm / 60 * t) + 0.3 * np.sin(4 * np.pi * bpm / 60 * t + 0.6)
    trace = np.array([152.0, 108.0, 91.0]) + rng.normal(0, 0.15, (n, 3))
    trace += np.cumsum(rng.normal(0, 0.02, n))[:, None] * np.array([1.0, 0.9, 0.85])
    return trace + np.outer(wave, np.array([0.33, 0.77, 0.53]) * strength)


def main() -> None:
    cases = {"butter": [], "filtfilt": [], "pos": [], "heart_rate": [], "regions": [], "background": []}

    for fps in (15.0, 24.0, 25.0, 29.97, 30.0, 60.0):
        b, a = butter(3, [PULSE_BAND[0] / (fps / 2), PULSE_BAND[1] / (fps / 2)], btype="band")
        cases["butter"].append({"fps": fps, "b": b.tolist(), "a": a.tolist()})

    for fps, n in ((30.0, 300), (25.0, 101)):
        x = rng.normal(0, 1, n).cumsum()
        b, a = butter(3, [PULSE_BAND[0] / (fps / 2), PULSE_BAND[1] / (fps / 2)], btype="band")
        cases["filtfilt"].append({"fps": fps, "x": x.tolist(), "y": filtfilt(b, a, x).tolist()})

    for fps, n in ((30.0, 120), (24.0, 97), (15.0, 60)):
        rgb = skin_trace(n, fps, 72, 0.2)
        cases["pos"].append({"fps": fps, "rgb": rgb.tolist(), "out": pos(rgb, fps).tolist()})

    for fps, seconds, bpm, strength in ((30.0, 30, 72, 0.15), (30.0, 20, 58, 0.3), (25.0, 30, 95, 0.1),
                                        (15.0, 24, 66, 0.25), (30.0, 30, 80, 0.0)):
        rgb = skin_trace(int(seconds * fps), fps, bpm, strength)
        f, p = spectrum(pulse(rgb, fps)[1], fps)
        cases["heart_rate"].append({"fps": fps, "rgb": rgb.tolist(), "bpm": 60 * peak_hz(f, p),
                                    "snr_db": snr_db(f, p)})

    for _ in range(6):
        center = rng.uniform([200, 150], [440, 330])
        d = rng.uniform(40, 110)
        tilt = rng.uniform(-0.3, 0.3)
        right, down = np.array([np.cos(tilt), np.sin(tilt)]), np.array([-np.sin(tilt), np.cos(tilt)])
        eyes = [center - 0.5 * d * right, center + 0.5 * d * right]
        nose = center + 0.45 * d * down
        mouth = [nose + 0.35 * d * down - 0.4 * d * right, nose + 0.35 * d * down + 0.4 * d * right]
        points = np.array([eyes[1], eyes[0], nose, mouth[1], mouth[0]]) + rng.normal(0, 1.5, (5, 2))
        shape = (480, 640, 3)
        cases["regions"].append({"points": points.tolist(), "width": 640, "height": 480,
                                 "rects": {k: list(v) for k, v in region_rects(points, shape).items()}})

    for width, height in ((640, 480), (1280, 720), (854, 480)):
        rects = background_rects(width, height)
        boxes = [[50, 40, 120, 150], [width - 140, 30, 110, 140], [width / 2 - 60, height / 2 - 80, 120, 160]]
        cases["background"].append({"width": width, "height": height, "rects": {k: list(v) for k, v in rects.items()},
                                    "boxes": boxes, "overlaps": [[bool(overlaps(np.array(b), r)) for r in rects.values()]
                                                                 for b in boxes]})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases))
    print(f"Saved {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
