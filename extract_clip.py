"""Extract the CLIP reference embeddings (protocol, Q4) for the clips in splits/part2_clips.csv.

    python extract_clip.py                                          # train and val
    python extract_clip.py --splits test dfd --frozen               # only after the freeze
    python extract_clip.py --splits test --frozen --compression c40 # the CRF 40 rerun

Same clips as extract_part2.py, without the averaged real versions: the CLIP
reference is a detector baseline, not part of the filtered check. Worker
processes read the frames and crop the faces; the main process runs CLIP.
Embeddings go to cache/part2/clip/, one .npz per clip, and are packed into
results/part2/clip_<splits>.npz at the end (part2_c40 for the CRF 40 rerun).

The first run downloads OpenAI's CLIP ViT-B/32 weights (about 600 MB) through
open_clip; see requirements-clip.txt.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import extract_part2
from rppg.clip_reference import FRAMES, MODEL, WEIGHTS, Embedder, face_crops

def plan(splits: list[str], compression: str = "c23") -> list[dict]:
    """One job per video file, with every clip read from it that drops frames without averaging."""
    jobs: dict[str, dict] = {}
    for clip in extract_part2.plan(splits, compression):
        if not clip["average"]:
            job = jobs.setdefault(clip["path"], {"kind": clip["kind"], "path": clip["path"], "cache": clip["cache"],
                                                 "versions": {}})
            job["versions"][clip["name"]] = clip["step"]
    return list(jobs.values())


def cache_path(job: dict, name: str) -> Path:
    return Path(job["cache"]) / "clip" / job["kind"] / f"{name}.npz"


def crops(job: dict) -> tuple[dict, dict]:
    """The job and its clips' face crops, or the error that stopped it."""
    try:
        return job, face_crops(job["path"], job["versions"], extract_part2.SECONDS)
    except Exception as err:  # reported at the end, not fatal
        return job, {"error": f"{type(err).__name__}: {err}"}


def save(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def pack(jobs: list[dict], out: Path) -> int:
    """All cached embeddings of the planned clips in one file: names, kinds, embeddings, faces found."""
    names, kinds, embeddings, faces = [], [], [], []
    for job in jobs:
        for name in job["versions"]:
            path = cache_path(job, name)
            if path.exists():
                with np.load(path) as z:
                    names.append(name)
                    kinds.append(job["kind"])
                    embeddings.append(z["embedding"])
                    faces.append(int(z["found"].sum()))
    np.savez_compressed(out, name=np.array(names), kind=np.array(kinds), model=np.array(f"{MODEL} ({WEIGHTS})"),
                        embedding=np.array(embeddings, dtype=np.float32).reshape(-1, 512),
                        faces=np.array(faces))
    return len(names)


def _worker() -> None:
    import cv2
    cv2.setNumThreads(1)


def main() -> int:
    cores = os.cpu_count() or 2
    parser = argparse.ArgumentParser(description="Extract the CLIP reference embeddings.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test", "dfd"])
    parser.add_argument("--frozen", action="store_true",
                        help="confirm the method is frozen; required for the test and DFD clips")
    parser.add_argument("--compression", choices=sorted(extract_part2.COMPRESSION), default="c23")
    parser.add_argument("--workers", type=int, default=max(1, cores // 2), help="processes that crop faces")
    parser.add_argument("--limit", type=int, help="only the first N videos (for trying things out)")
    args = parser.parse_args()

    problem = extract_part2.check_run(args.splits, args.frozen, args.compression)
    if problem:
        print(problem)
        return 1
    print(f"Loading CLIP {MODEL} ({WEIGHTS}); the first run downloads the weights.")
    embed = Embedder(threads=max(1, cores - args.workers))
    if embed([np.full((224, 224, 3), 128, np.uint8)]).shape != (1, 512):
        print("CLIP returned an unexpected embedding size.")
        return 1

    jobs = plan(args.splits, args.compression)[:args.limit]
    todo = [job for job in jobs if not all(cache_path(job, n).exists() for n in job["versions"])]
    clips = sum(len(job["versions"]) for job in jobs)
    print(f"{len(jobs)} videos, {clips} clips ({len(todo)} videos still to embed), {args.workers} workers")

    failed, start = [], time.time()
    with Pool(args.workers, initializer=_worker) as pool:
        for i, (job, result) in enumerate(pool.imap_unordered(crops, todo), 1):
            if "error" in result:
                failed.append((job["path"], result["error"]))
            else:
                for name, clip in result.items():
                    if not clip["crops"]:
                        failed.append((name, "no face in any of the chosen frames"))
                        continue
                    save(cache_path(job, name),
                         {"embedding": embed(clip["crops"]).mean(axis=0), "frames": clip["frames"],
                          "found": clip["found"]})
            if i % 100 == 0 or i == len(todo):
                left = (len(todo) - i) * (time.time() - start) / i
                print(f"  {i}/{len(todo)} videos done, about {left / 60:.0f} min left", flush=True)

    results = extract_part2.folders(args.compression)[1]
    results.mkdir(parents=True, exist_ok=True)
    out = results / f"clip_{'_'.join(args.splits)}.npz"
    packed = pack(jobs, out)
    print(f"Saved {out}: {packed} of {clips} clips embedded ({FRAMES} frames each), {len(failed)} failed")
    for what, error in failed[:5]:
        print(f"  {what}: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
