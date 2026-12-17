"""Estimate heart rate from a face video with rPPG.

Examples:
    python extract_pulse.py me_test.mov
    python extract_pulse.py me_test.mov --true-bpm 72 --show
    python extract_pulse.py data/original_sequences/youtube/c23/videos/000.mp4 --method chrom
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from rppg import METHODS, bandpass, detect_artifacts, estimate, estimate_windowed, extract_traces


def analyze(traces, method: str = "pos"):
    """Pulse signal, whole-video estimate and windowed estimate for every region."""
    fps = traces.fps
    artifacts = detect_artifacts(traces.luminance, traces.boxes, fps)
    results = {}
    for region, rgb in traces.rgb.items():
        pulse = bandpass(METHODS[method](rgb, fps), fps)
        results[region] = {
            "pulse": pulse,
            "whole": estimate(pulse, fps),
            "windowed": estimate_windowed(pulse, fps, artifacts=artifacts),
        }
    return results, artifacts


def save_plot(path: str, title: str, fps: float, results: dict, artifacts: np.ndarray,
              true_bpm: float | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regions = list(results)
    fig = plt.figure(figsize=(13, 2.3 * len(regions) + 2.6))
    grid = fig.add_gridspec(len(regions) + 1, 2, width_ratios=[2.2, 1])
    t = np.arange(len(artifacts)) / fps

    for i, region in enumerate(regions):
        r = results[region]
        ax = fig.add_subplot(grid[i, 0])
        ax.plot(t, r["pulse"], lw=0.7, color="tab:blue")
        _shade(ax, t, artifacts)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylabel(region)
        ax.set_yticks([])

        ax = fig.add_subplot(grid[i, 1])
        whole = r["whole"]
        ax.plot(whole.freqs * 60, whole.power, lw=1, color="tab:blue")
        ax.axvline(whole.bpm, color="tab:red", ls="--", lw=1)
        if true_bpm:
            ax.axvline(true_bpm, color="tab:green", ls=":", lw=1.5)
        ax.set_yticks([])
        ax.set_title(f"{whole.bpm:.0f} bpm (whole), {r['windowed'].median_bpm:.0f} bpm (windowed), "
                     f"SNR {whole.snr_db:.1f} dB", fontsize=8)

    ax = fig.add_subplot(grid[-1, :])
    w = results["combined"]["windowed"]
    ax.scatter(w.times[w.clean], w.bpm[w.clean], s=14, color="tab:blue", label="clean window")
    ax.scatter(w.times[~w.clean], w.bpm[~w.clean], s=14, color="lightgray", label="artifact window")
    ax.axhline(w.median_bpm, color="tab:red", ls="--", lw=1, label=f"median {w.median_bpm:.0f} bpm")
    if true_bpm:
        ax.axhline(true_bpm, color="tab:green", ls=":", lw=1.5, label=f"reference {true_bpm:.0f} bpm")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("bpm (10 s windows)")
    ax.legend(fontsize=8, loc="upper right", ncol=4)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _shade(ax, t, mask):
    """Gray out stretches flagged as artifacts."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    for start, end in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[start], t[min(end, len(t)) - 1], color="lightgray", alpha=0.6, lw=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="rPPG heart rate from a face video")
    ap.add_argument("video", help="video file, or a webcam index such as 0")
    ap.add_argument("--method", choices=sorted(METHODS), default="pos")
    ap.add_argument("--true-bpm", type=float, help="reference heart rate, e.g. from a watch")
    ap.add_argument("--out", help="output prefix (default: results/<video name>)")
    ap.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="fixed face box instead of tracking")
    ap.add_argument("--seconds", type=float, help="only process the first N seconds")
    ap.add_argument("--show", action="store_true", help="show tracked regions while processing")
    args = ap.parse_args()

    source = int(args.video) if args.video.isdigit() else args.video
    name = "webcam" if isinstance(source, int) else os.path.splitext(os.path.basename(args.video))[0]
    out = args.out or os.path.join("results", name)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    try:
        traces = extract_traces(source, fixed_box=args.box, show=args.show, max_seconds=args.seconds)
    except (IOError, RuntimeError, FileNotFoundError) as err:
        sys.exit(f"error: {err}")
    n = len(traces.rgb["combined"])
    print(f"{traces.n_frames} frames at {traces.fps:.1f} fps, face missed in {traces.n_missed}")
    if n < traces.fps * 10:
        print("warning: under 10 s of face video, estimates will be unreliable")

    results, artifacts = analyze(traces, args.method)
    print(f"{artifacts.mean():.0%} of frames flagged for motion or lighting changes\n")

    print(f"{'region':<12} {'whole':>7} {'windowed':>9} {'snr_db':>7}")
    for region, r in results.items():
        print(f"{region:<12} {r['whole'].bpm:7.1f} {r['windowed'].median_bpm:9.1f} {r['whole'].snr_db:7.2f}")

    final = results["combined"]["windowed"]
    print(f"\nestimate: {final.median_bpm:.1f} bpm ({final.n_clean}/{len(final.bpm)} clean windows)")
    if args.true_bpm:
        print(f"reference: {args.true_bpm:.0f} bpm, error {final.median_bpm - args.true_bpm:+.1f} bpm")

    header = "t," + ",".join(results) + ",artifact"
    columns = [np.arange(n) / traces.fps] + [r["pulse"] for r in results.values()] + [artifacts]
    np.savetxt(out + "_signals.csv", np.column_stack(columns), delimiter=",", header=header,
               comments="", fmt="%.6g")
    save_plot(out + "_pulse.png", f"rPPG ({args.method.upper()}): {name}", traces.fps, results,
              artifacts, args.true_bpm)
    print(f"saved {out}_pulse.png and {out}_signals.csv")


if __name__ == "__main__":
    main()
