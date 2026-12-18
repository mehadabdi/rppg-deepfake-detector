"""WHOOP sanity check (protocol): does the pipeline find a real pulse on a real camera?

    python whoop_check.py my_recording.mov --whoop 76

Takes the first 60 s of a webcam recording of a still face and measures the
heart rate exactly as Part 2 does on its clips (pooled face, POS, highest peak
between 0.7 and 3 Hz), over the whole minute and over each 4 s window. WHOOP's
average for the same minute is the reference, not ground truth. The check
passes when the full-minute rate is within 5 BPM of it. A miss means finding
the cause (a bug, a bad recording), never tuning a setting to fit this one
recording. Results go to results/whoop_check.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rppg.clips import extract_clip
from rppg.part2 import filled, peak_hz, pulse, spectrum

SECONDS, WINDOW, TOLERANCE = 60.0, 4.0, 5.0
OUT = Path("results/whoop_check.json")


def heart_rate(rgb: np.ndarray, fps: float) -> float:
    """Part 2's heart rate: the highest pulse-band peak of the POS signal, in BPM."""
    f, p = spectrum(pulse(rgb, fps)[1], fps)
    return 60 * peak_hz(f, p)


def check(video: Path, whoop: float) -> dict:
    traces = extract_clip(str(video), seconds=SECONDS)
    fps, face = float(traces["fps"]), filled(traces["face"])
    if face is None:
        raise ValueError("the face was missing in too many frames")
    n = int(WINDOW * fps)
    windows = np.array([heart_rate(face[i:i + n], fps) for i in range(0, len(face) - n + 1, n)])
    full = heart_rate(face, fps)
    errors = np.abs(windows - whoop)
    return {"video": video.name, "seconds": round(len(face) / fps, 1), "fps": round(fps, 2),
            "whoop_bpm": whoop, "pipeline_bpm": round(full, 1), "difference_bpm": round(full - whoop, 1),
            "passed": bool(abs(full - whoop) <= TOLERANCE),
            "window_bpm": windows.round(1).tolist(),
            "window_mean_abs_error_bpm": round(float(errors.mean()), 1),
            "windows_within_5_bpm": f"{int((errors <= TOLERANCE).sum())} of {len(errors)}"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare the pipeline's heart rate with WHOOP's.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--whoop", type=float, required=True, help="WHOOP's average heart rate for that minute")
    args = parser.parse_args()

    try:
        report = check(args.video, args.whoop)
    except (IOError, RuntimeError, ValueError) as err:
        print(f"Couldn't measure {args.video}: {err}. Record again with the whole face in view.")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))
    if report["seconds"] < SECONDS - 5:
        print(f"Only {report['seconds']} s of face were usable; the check expects a full minute.")
    verdict = "passed" if report["passed"] else "missed: find the cause before the freeze"
    print(f"Pipeline {report['pipeline_bpm']} BPM vs WHOOP {report['whoop_bpm']} BPM "
          f"({report['difference_bpm']:+} BPM): {verdict}")
    print(f"4 s windows: mean error {report['window_mean_abs_error_bpm']} BPM, "
          f"{report['windows_within_5_bpm']} within 5 BPM. Saved {OUT}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
