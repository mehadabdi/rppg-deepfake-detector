"""WHOOP sanity check (protocol): does the pipeline find a real pulse on a real camera?

    python whoop_check.py my_recording.mov --whoop 76

Takes the first 60 s of a webcam recording of a still face and measures the
heart rate exactly as Part 2 does on its clips (pooled face, POS, highest peak
between 0.7 and 3 Hz), over the whole minute and over each 4 s window. WHOOP's
average for the same minute is the reference, not ground truth. The check
passes when the full-minute rate is within 5 BPM of it.

The wall is measured the same way, from the two top corners Part 2 uses as
background. A lamp that flickers or a screen that changes puts its beat on the
wall as well as the face, so when the wall's rate is within 5 BPM of the face's,
the recording is redone instead of counted. A miss on a clean recording means
finding the cause (a bug, a bad recording), never tuning a setting to fit this
one recording. Results go to results/whoop_check.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

from rppg.clips import BACKGROUND, extract_clip
from rppg.part2 import OVERLAP_LIMIT, filled, peak_hz, pulse, snr_db, spectrum

SECONDS, WINDOW, TOLERANCE = 60.0, 4.0, 5.0
OUT = Path("results/whoop_check.json")


def heart_rate(rgb: np.ndarray, fps: float) -> Tuple[float, float]:
    """Part 2's heart rate (the highest pulse-band peak of the POS signal, in BPM) and its SNR in dB."""
    f, p = spectrum(pulse(rgb, fps)[1], fps)
    return 60 * peak_hz(f, p), snr_db(f, p)


def wall(traces: dict) -> Tuple[List[str], np.ndarray]:
    """The top corners pooled, leaving out a corner the face covered in more than 10% of frames."""
    covered = np.asarray(traces["bg_overlap"], dtype=float).mean(axis=0)
    clear = [name for name, share in zip(BACKGROUND, covered) if share <= OVERLAP_LIMIT]
    if not clear:
        raise ValueError("the head covers both top corners; record again with wall showing above it")
    return clear, filled(np.mean([traces[name] for name in clear], axis=0))


def judge(face_bpm: float, wall_bpm: float, whoop: float) -> Tuple[bool, bool]:
    """Whether the wall beats with the face, and whether the check passed."""
    lit = abs(wall_bpm - face_bpm) <= TOLERANCE
    return lit, abs(face_bpm - whoop) <= TOLERANCE and not lit


def check(video: Path, whoop: float) -> dict:
    traces = extract_clip(str(video), seconds=SECONDS)
    fps, face = float(traces["fps"]), filled(traces["face"])
    if face is None:
        raise ValueError("the face was missing in too many frames; record again with the whole face in view")
    corners, background = wall(traces)
    n = int(WINDOW * fps)
    windows = np.array([heart_rate(face[i:i + n], fps)[0] for i in range(0, len(face) - n + 1, n)])
    full, face_snr = heart_rate(face, fps)
    wall_bpm, wall_snr = heart_rate(background, fps)
    lit, passed = judge(full, wall_bpm, whoop)
    errors = np.abs(windows - whoop)
    return {"video": video.name, "seconds": round(len(face) / fps, 1), "fps": round(fps, 2),
            "whoop_bpm": whoop, "pipeline_bpm": round(full, 1), "difference_bpm": round(full - whoop, 1),
            "face_snr_db": round(face_snr, 1), "wall_bpm": round(wall_bpm, 1), "wall_snr_db": round(wall_snr, 1),
            "wall_corners": corners, "wall_beats_with_face": lit, "passed": passed,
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
        print(f"Couldn't measure {args.video}: {err}.")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))
    if report["seconds"] < SECONDS - 5:
        print(f"Only {report['seconds']} s of face were usable; the check expects a full minute.")
    if report["wall_beats_with_face"]:
        verdict = "the wall beats with the face, so the light did it: record again in daylight"
    else:
        verdict = "passed" if report["passed"] else "missed: find the cause before the freeze"
    print(f"Pipeline {report['pipeline_bpm']} BPM vs WHOOP {report['whoop_bpm']} BPM "
          f"({report['difference_bpm']:+} BPM), wall {report['wall_bpm']} BPM: {verdict}")
    print(f"4 s windows: mean error {report['window_mean_abs_error_bpm']} BPM, "
          f"{report['windows_within_5_bpm']} within 5 BPM. Saved {OUT}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
