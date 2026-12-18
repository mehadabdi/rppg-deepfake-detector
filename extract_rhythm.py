"""Extract the Q5 decoder-rhythm series for the clips in splits/part2_clips.csv.

    python extract_rhythm.py                                          # train and val
    python extract_rhythm.py --splits test dfd --frozen               # only after the freeze
    python extract_rhythm.py --splits test --frozen --compression c40 # the CRF 40 rerun

The clips and frame rates are exactly those of extract_part2.py: generated clips
at their own rate, and each real video at every generator rate it can be
matched to, by dropping frames and, for the filtered check, by averaging them.
Each video file is decoded once for all of its clips. Re-encoding uses the
ffmpeg that comes with imageio-ffmpeg, so every machine runs the same build.

Series go to cache/part2/rhythm/, one .npz per clip. At the end they are packed
into results/part2/rhythm_<splits>.npz, with a per-clip summary next to it. The
CRF 40 rerun uses cache/part2_c40/ and results/part2_c40/ instead.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import extract_part2
from rppg.rhythm import measure

FIELDS = ["kind", "name", "step", "average", "fps", "n_frames", "width", "height",
          "b_frames", "reencoded_b_frames", "seconds", "error"]

_ffmpeg = ""   # set in each worker


def plan(splits: list[str], compression: str = "c23") -> list[dict]:
    """One job per video file, with every clip that is read from it."""
    jobs: dict[str, dict] = {}
    for clip in extract_part2.plan(splits, compression):
        job = jobs.setdefault(clip["path"], {"kind": clip["kind"], "path": clip["path"], "cache": clip["cache"],
                                             "versions": {}})
        job["versions"][clip["name"]] = (clip["step"], clip["average"])
    # A real video feeds up to four clips and takes longest, so those start first.
    return sorted(jobs.values(), key=lambda job: job["kind"] != "real")


def cache_path(job: dict, name: str) -> Path:
    return Path(job["cache"]) / "rhythm" / job["kind"] / f"{name}.npz"


def find_ffmpeg() -> tuple[str, str]:
    """imageio-ffmpeg's build (or IMAGEIO_FFMPEG_EXE if set) and its version line."""
    from imageio_ffmpeg import get_ffmpeg_exe

    exe = get_ffmpeg_exe()
    encoders = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if " libx264 " not in encoders:
        raise RuntimeError(f"{exe} has no libx264 encoder")
    return exe, subprocess.run([exe, "-version"], capture_output=True, text=True).stdout.splitlines()[0]


def save(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def b_share(types) -> float | str:
    types = str(types)
    return round(types.count("B") / len(types), 3) if types else ""


def run(job: dict) -> list[dict]:
    start, kind = time.time(), job["kind"]
    rows = [{"kind": kind, "name": name, "step": step, "average": average}
            for name, (step, average) in job["versions"].items()]
    try:
        if not all(cache_path(job, row["name"]).exists() for row in rows):
            for name, arrays in measure(job["path"], job["versions"], extract_part2.SECONDS, _ffmpeg).items():
                save(cache_path(job, name), arrays)
        for row in rows:
            with np.load(cache_path(job, row["name"])) as z:
                row.update(fps=round(float(z["fps"]), 3), n_frames=int(z["n_frames"]),
                           width=int(z["frame_size"][0]), height=int(z["frame_size"][1]),
                           b_frames=b_share(z["types"]) if "types" in z else "",
                           reencoded_b_frames=b_share(z["reencoded_types"]) if "reencoded_types" in z else "",
                           error="")
    except Exception as err:  # keep going; failures are listed in the summary
        for row in rows:
            row["error"] = f"{type(err).__name__}: {err}"
    for row in rows:
        row["seconds"] = round(time.time() - start, 2)
    return rows


def pack(jobs: list[dict], out: Path, ffmpeg_version: str) -> int:
    """All cached series of the planned clips in one file, keyed kind/name/series."""
    arrays = {"ffmpeg_version": np.array(ffmpeg_version)}
    for job in jobs:
        for name in job["versions"]:
            path = cache_path(job, name)
            if path.exists():
                with np.load(path) as z:
                    arrays.update({f"{job['kind']}/{name}/{key}": z[key] for key in z.files})
    np.savez_compressed(out, **arrays)
    return sum(key.endswith("/sharpness") and key.count("/") == 2 for key in arrays)


def _worker(ffmpeg: str) -> None:
    global _ffmpeg
    import cv2
    cv2.setNumThreads(1)
    _ffmpeg = ffmpeg


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract the Q5 decoder-rhythm series.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test", "dfd"])
    parser.add_argument("--frozen", action="store_true",
                        help="confirm the method is frozen; required for the test and DFD clips")
    parser.add_argument("--compression", choices=sorted(extract_part2.COMPRESSION), default="c23")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, help="only the first N videos (for trying things out)")
    args = parser.parse_args()

    problem = extract_part2.check_run(args.splits, args.frozen, args.compression)
    if problem:
        print(problem)
        return 1
    try:
        ffmpeg, version = find_ffmpeg()
    except (ImportError, OSError, RuntimeError) as err:
        print(f"Can't re-encode: {err}. Run `pip install -r requirements.txt` and try again.")
        return 1
    jobs = plan(args.splits, args.compression)[:args.limit]
    clips = sum(len(job["versions"]) for job in jobs)
    todo = sum(not all(cache_path(job, n).exists() for n in job["versions"]) for job in jobs)
    print(f"{len(jobs)} videos, {clips} clips ({todo} videos still to measure), {args.workers} workers")
    print(f"Re-encoding with {version}")

    rows, start = [], time.time()
    with Pool(args.workers, initializer=_worker, initargs=(ffmpeg,)) as pool:
        for i, result in enumerate(pool.imap_unordered(run, jobs), 1):
            rows.extend(result)
            if i % 100 == 0 or i == len(jobs):
                left = (len(jobs) - i) * (time.time() - start) / i
                print(f"  {i}/{len(jobs)} videos done, about {left / 60:.0f} min left", flush=True)

    results = extract_part2.folders(args.compression)[1]
    results.mkdir(parents=True, exist_ok=True)
    stem = f"rhythm_{'_'.join(args.splits)}"
    with (results / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["kind"], r["name"])))
    packed = pack(jobs, results / f"{stem}.npz", version)
    failed = [r for r in rows if r["error"]]
    print(f"Saved {results / stem}.npz and .csv: {packed} clips measured, {len(failed)} failed")
    for r in failed[:5]:
        print(f"  {r['name']}: {r['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
