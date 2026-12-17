"""Extract per-video rPPG features from a FaceForensics++ download.

    python extract_features.py data --out results/features_c23.csv
    python extract_features.py data --compression c40 --workers 4

Color traces are cached in cache/ so features can be recomputed without
re-reading the videos.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from typing import Optional

import numpy as np
import pandas as pd

from rppg.features import video_features
from rppg.video import Traces, extract_traces

SOURCES = {
    "original": "original_sequences/youtube",
    "Deepfakes": "manipulated_sequences/Deepfakes",
    "NeuralTextures": "manipulated_sequences/NeuralTextures",
    "Face2Face": "manipulated_sequences/Face2Face",
    "FaceSwap": "manipulated_sequences/FaceSwap",
    "FaceShifter": "manipulated_sequences/FaceShifter",
}




def build_manifest(data_dir: str, compression: str) -> pd.DataFrame:
    rows = []
    for manipulation, rel in SOURCES.items():
        folder = os.path.join(data_dir, rel, compression, "videos")
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith(".mp4"):
                stem = name[:-4]
                rows.append({"video": stem, "manipulation": manipulation,
                             "label": int(manipulation != "original"),
                             "target": stem.split("_")[0], "path": os.path.join(folder, name)})
    if not rows:
        sys.exit(f"no videos found under {data_dir} for {compression}")
    df = pd.DataFrame(rows)
    df["group"] = _groups(df)
    return df


def _groups(df: pd.DataFrame) -> pd.Series:
    """Connect every video to the source videos it was built from, so a real video
    and all fakes derived from it land on the same side of a train/test split."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for stem in df["video"]:
        ids = stem.split("_")
        for other in ids[1:]:
            parent[find(ids[0])] = find(other)
        find(ids[0])
    return df["video"].map(lambda s: find(s.split("_")[0]))


def _cache_path(cache_dir: str, row) -> str:
    return os.path.join(cache_dir, f"{row['manipulation']}__{row['video']}.npz")


_META = ("fps", "n_frames", "n_missed", "boxes")


def load_or_extract(row, cache_dir: str, regions: str = "box", detect_every: int = 1,
                    max_seconds: Optional[float] = None) -> Traces:
    path = _cache_path(cache_dir, row)
    if os.path.isfile(path):
        z = np.load(path)
        rgb = {name: z[name] for name in z.files if name not in _META}
        boxes = z["boxes"] if z["boxes"].size else None
        return Traces(fps=float(z["fps"]), rgb=rgb, boxes=boxes,
                      n_frames=int(z["n_frames"]), n_missed=int(z["n_missed"]))
    traces = extract_traces(row["path"], detect_every=detect_every, regions=regions,
                            max_seconds=max_seconds)
    np.savez_compressed(path, fps=traces.fps, n_frames=traces.n_frames, n_missed=traces.n_missed,
                        boxes=traces.boxes if traces.boxes is not None else np.empty(0), **traces.rgb)
    return traces


def _work(args):
    row, cache_dir, method, seconds, regions, detect_every = args
    start = time.time()
    try:
        traces = load_or_extract(row, cache_dir, regions, detect_every, seconds)
        feats = video_features(traces, method, seconds)
        feats.update(n_frames=traces.n_frames, missed_frac=traces.n_missed / max(traces.n_frames, 1),
                     error="")
    except Exception as err:  # keep going; failures are reported in the CSV
        feats = {"error": f"{type(err).__name__}: {err}"}
    feats.update({k: row[k] for k in ("video", "manipulation", "label", "target", "group")})
    feats["elapsed_s"] = round(time.time() - start, 2)
    return feats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--compression", default="c23", choices=["raw", "c23", "c40"])
    ap.add_argument("--method", default="pos", choices=["pos", "chrom", "green"])
    ap.add_argument("--regions", default="landmarks", choices=["box", "landmarks"],
                    help="box: forehead and cheeks inside a face box; landmarks: seven regions "
                         "placed from facial landmarks, including around the mouth")
    ap.add_argument("--detect-every", type=int, default=1,
                    help="run the face detector every Nth frame and hold the tracked face in between "
                         "(faster, but region positions then move in steps)")
    ap.add_argument("--seconds", type=float, default=10.0,
                    help="crop every video to its first N seconds (default 10; 0 = full length)")
    ap.add_argument("--out", help="CSV path (default: results/features_<compression>.csv)")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, help="only process the first N videos (for testing)")
    args = ap.parse_args()

    tag = args.compression + ("_landmarks" if args.regions == "landmarks" else "")
    if args.detect_every > 1:
        tag += f"_every{args.detect_every}"
    out = args.out or os.path.join("results", f"features_{tag}.csv")
    cache_dir = os.path.join(args.cache, tag)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    manifest = build_manifest(args.data_dir, args.compression)
    if args.limit:
        manifest = manifest.groupby("manipulation", group_keys=False).head(args.limit)
    print(f"{len(manifest)} videos: " + ", ".join(f"{k} {v}" for k, v in
                                                 manifest["manipulation"].value_counts().items()))

    seconds = args.seconds or None
    jobs = [(row, cache_dir, args.method, seconds, args.regions, args.detect_every)
            for row in manifest.to_dict("records")]
    rows, start = [], time.time()
    with Pool(args.workers) as pool:
        for i, feats in enumerate(pool.imap_unordered(_work, jobs), 1):
            rows.append(feats)
            if i % 10 == 0 or i == len(jobs):
                rate = i / (time.time() - start)
                print(f"  {i}/{len(jobs)} done, ~{(len(jobs) - i) / rate / 60:.1f} min left", flush=True)

    df = pd.DataFrame(rows).sort_values(["manipulation", "video"])
    df.to_csv(out, index=False)
    failed = df["error"].fillna("").astype(bool).sum()
    print(f"saved {out} ({len(df)} rows, {failed} failed)")


if __name__ == "__main__":
    main()
