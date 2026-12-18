"""Extract Part 2 color traces for the clips in splits/part2_clips.csv.

    python extract_part2.py                                          # train and val
    python extract_part2.py --splits test dfd --frozen               # only after the freeze
    python extract_part2.py --splits test --frozen --compression c40 # the CRF 40 rerun

Generated clips are read at their own frame rate. Each real video is read once
for every generator frame rate it can be matched to: with frames dropped (the
main comparison) and, where frames are dropped, with each group of frames
averaged instead (the filtered check). Traces go to cache/part2/, one .npz per
clip, and a per-clip summary to results/part2/. The CRF 40 rerun reads the
CRF 40 clips and the FF++ c40 originals and uses cache/part2_c40/ and
results/part2_c40/ instead.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from make_part2_splits import CLIP_LIST, GENERATOR_FPS, REAL_VIDEOS, rate_step
from rppg.clips import extract_clip

SECONDS = 4.0
SYNTHFORENSICS = Path("data/synthforensics")
CACHE = Path("cache/part2")
RESULTS = Path("results/part2")
# Folder names for each compression: SynthForensics version, FF++ version. Only the
# test split has CRF 40 clips, and DFD was downloaded at c23 only.
COMPRESSION = {"c23": ("crf23", "c23"), "c40": ("crf40", "c40")}


def folders(compression: str = "c23") -> tuple[Path, Path]:
    """Cache and results folders. The CRF 40 rerun keeps its own, next to the main run's."""
    if compression == "c23":
        return CACHE, RESULTS
    return CACHE.with_name(f"{CACHE.name}_{compression}"), RESULTS.with_name(f"{RESULTS.name}_{compression}")


def _swap(path: Path, old: str, new: str) -> Path:
    return Path(*(new if part == old else part for part in path.parts))


def plan(splits: list[str], compression: str = "c23") -> list[dict]:
    """One job per generated clip, and per real video, matched frame rate and variant."""
    clip_version, real_version = COMPRESSION[compression]
    cache = str(folders(compression)[0])
    with CLIP_LIST.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in splits]
    jobs, reals = {}, {}
    for r in rows:
        path = _swap(SYNTHFORENSICS / r["clip"], "crf23", clip_version)
        jobs[path.stem] = {"kind": "generated", "name": path.stem, "path": str(path), "step": 1, "average": False,
                           "cache": cache}
        dataset = "dfd" if r["split"] == "dfd" else "ffpp"
        reals[(dataset, r["source"])] = float(r["real_fps"])
    for (dataset, source), fps in sorted(reals.items()):
        path = _swap(REAL_VIDEOS[dataset], "c23", real_version) / f"{source}.mp4"
        for step in sorted({rate_step(fps, g) for g in GENERATOR_FPS.values()} - {None}):
            for average in ([False, True] if step > 1 else [False]):
                name = f"{source}__step{step}" + ("_avg" if average else "")
                jobs[name] = {"kind": "real", "name": name, "path": str(path), "step": step, "average": average,
                              "cache": cache}
    return list(jobs.values())


def cache_path(job: dict) -> Path:
    return Path(job["cache"]) / job["kind"] / f"{job['name']}.npz"


def check_run(splits: list[str], frozen: bool, compression: str) -> str:
    """Why a requested run isn't allowed, or an empty string."""
    if {"test", "dfd"} & set(splits) and not frozen:
        return "Test and DFD clips are only processed after the freeze (protocol, order of work, step 6)."
    if compression != "c23" and set(splits) != {"test"}:
        return "The CRF 40 rerun covers the test split only."
    return ""


def run(job: dict) -> dict:
    start, out = time.time(), cache_path(job)
    summary = {k: job[k] for k in ("kind", "name", "step", "average")}
    try:
        if out.exists():
            z = np.load(out)
        else:
            z = extract_clip(job["path"], SECONDS, job["step"], job["average"])
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp.npz")
            np.savez_compressed(tmp, **z)
            os.replace(tmp, out)
        summary.update(fps=round(float(z["fps"]), 3), n_frames=int(z["n_frames"]), n_skipped=int(z["n_skipped"]),
                       found=round(float(np.mean(z["found"])), 3),
                       face_pixels=int(np.median(z["counts"].sum(axis=1))),
                       width=int(z["frame_size"][0]), height=int(z["frame_size"][1]), error="")
    except Exception as err:  # keep going; failures are listed in the summary
        summary["error"] = f"{type(err).__name__}: {err}"
    summary["seconds"] = round(time.time() - start, 2)
    return summary


def _quiet_worker() -> None:
    import cv2
    cv2.setNumThreads(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract Part 2 color traces.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test", "dfd"])
    parser.add_argument("--frozen", action="store_true",
                        help="confirm the method is frozen; required for the test and DFD clips")
    parser.add_argument("--compression", choices=sorted(COMPRESSION), default="c23")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, help="only the first N jobs (for trying things out)")
    args = parser.parse_args()

    problem = check_run(args.splits, args.frozen, args.compression)
    if problem:
        print(problem)
        return 1
    jobs = plan(args.splits, args.compression)[:args.limit]
    todo = sum(not cache_path(j).exists() for j in jobs)
    print(f"{len(jobs)} clips ({todo} still to extract) using {args.workers} workers")

    summaries, start = [], time.time()
    with Pool(args.workers, initializer=_quiet_worker) as pool:
        for i, summary in enumerate(pool.imap_unordered(run, jobs, chunksize=4), 1):
            summaries.append(summary)
            if i % 100 == 0 or i == len(jobs):
                left = (len(jobs) - i) * (time.time() - start) / i
                print(f"  {i}/{len(jobs)} done, about {left / 60:.0f} min left", flush=True)

    results = folders(args.compression)[1]
    results.mkdir(parents=True, exist_ok=True)
    out = results / f"extraction_{'_'.join(args.splits)}.csv"
    fields = ["kind", "name", "step", "average", "fps", "n_frames", "n_skipped", "found", "face_pixels",
              "width", "height", "seconds", "error"]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(sorted(summaries, key=lambda s: (s["kind"], s["name"])))
    failed = [s for s in summaries if s["error"]]
    print(f"Saved {out}: {len(summaries) - len(failed)} clips extracted, {len(failed)} failed")
    for s in failed[:5]:
        print(f"  {s['name']}: {s['error']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
