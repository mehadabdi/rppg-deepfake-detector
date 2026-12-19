"""External check (protocol): the frozen detectors on clips from outside the datasets.

    python score_external.py          # once, after the freeze

Put the clips in data/external/generated/ (Sora, Veo and other commercial
generators, each clearly showing a face) and data/external/real/ (phone videos
recorded for this with the consent of everyone in them). Like every real clip in
Part 2, each clip is read at the first training frame rate it can be matched to
(25, 24, 16 or 8 fps) by keeping every k-th frame, measured with the frozen
pipeline (Q1-Q3, Q5 and CLIP), and scored by every frozen detector.

Reported: the share of generated and of real clips each detector flags (score of
0.5 or more), Q1 pass rates with the frozen thresholds, and every clip's scores.
Results go to results/part2/external_report.json. The clips are never committed.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import part2_final as final
from extract_rhythm import find_ffmpeg
from make_part2_splits import rate_step
from rppg.clip_reference import Embedder, face_crops
from rppg.clips import extract_clip
from rppg.part2 import clip_measures
from rppg.rhythm import measure
from analyze_rhythm import clip_row

FOLDER = Path("data/external")
OUT = Path("results/part2/external_report.json")
TARGET_FPS = (25, 24, 16, 8)
VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
SECONDS = 4.0


def step_for(path: Path) -> tuple[float, int | None]:
    """The clip's frame rate, and the step that brings it to the first matching training rate."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    steps = [rate_step(fps, target) for target in TARGET_FPS] if fps > 0 else []
    return fps, next((s for s in steps if s is not None), None)


def features(path: Path, step: int, ffmpeg: str, embed: Embedder) -> dict:
    """Every measure the frozen detectors use, for one clip read at `step`."""
    name = path.stem
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = clip_measures(extract_clip(str(path), seconds=SECONDS, step=step), name)
    series = measure(str(path), {name: (step, False)}, SECONDS, ffmpeg)[name]
    row.update({k: v for k, v in clip_row(name, {"kind": "external", **series}).items()
                if k not in ("name", "kind", "step", "average", "fps")})
    crops = face_crops(str(path), {name: step}, SECONDS)[name]["crops"]
    embedding = embed(crops).mean(axis=0) if crops else np.full(512, np.nan)
    row.update(zip(final.CLIP, embedding))
    return row


def main() -> int:
    manifest_path, _ = final.paths(dry_run=False)
    if not manifest_path.exists():
        print("Part 2 isn't frozen yet. The external clips are scored once, after the freeze.")
        return 1
    frozen = json.loads(manifest_path.read_text())
    models = final.load_models(frozen)
    clips = [(kind, p) for kind in ("generated", "real") for p in sorted((FOLDER / kind).glob("*"))
             if p.suffix.lower() in VIDEO]
    if not clips:
        print(f"No clips in {FOLDER}/generated or {FOLDER}/real.")
        return 1
    ffmpeg, _ = find_ffmpeg()
    embed = Embedder()

    rows, skipped = [], []
    for kind, path in clips:
        fps, step = step_for(path)
        if step is None:
            skipped.append({"clip": path.name, "fps": fps, "reason": "no training frame rate within 10%"})
            continue
        try:
            rows.append({"clip": path.name, "kind": kind, "source_fps": fps, "step": step,
                         **features(path, step, ffmpeg, embed)})
        except Exception as err:  # reported, not fatal
            skipped.append({"clip": path.name, "fps": fps, "reason": f"{type(err).__name__}: {err}"})
        print(f"  {kind:9s} {path.name}: {'ok' if rows and rows[-1]['clip'] == path.name else 'skipped'}")

    table = pd.DataFrame(rows)
    final.apply_q1_signature(table, frozen)
    for name, model in models.items():
        table[f"score_{name}"] = model.predict_proba(table[final.DETECTORS[name]].to_numpy(float))[:, 1]
    report = {"frozen": frozen["frozen"], "skipped": skipped,
              "share_flagged": {name: {kind: float((d[f"score_{name}"] >= 0.5).mean()) for kind, d in table.groupby("kind")}
                                for name in models},
              "q1_pass": {kind: float(d["q1_pass"].mean()) for kind, d in table.groupby("kind")},
              "n": table["kind"].value_counts().to_dict(),
              "clips": table[["clip", "kind", "source_fps", "step", "q1_pass"] +
                             [f"score_{name}" for name in models]].to_dict(orient="records")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, default=float))
    print(f"Saved {OUT}")
    for name, shares in report["share_flagged"].items():
        print(f"  {name:14s} flagged: " + ", ".join(f"{k} {v:.0%}" for k, v in shares.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
