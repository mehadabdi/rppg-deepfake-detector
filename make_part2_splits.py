"""Build the Part 2 clip lists from the SynthForensics split files.

Two steps, both seeded with 20261217 as the protocol fixes:

    python make_part2_splits.py dfd      # draw the 120 DFD source videos
    python make_part2_splits.py clips    # once the real videos are downloaded

`clips` gives every source video its generator-mode combinations. In train,
val and DFD, a source video only gets combinations its real video can be
matched to by frame rate (up to 4, 5 and 5), keeping the counts per
combination as even as possible. Test source videos get all 15. The held-out
generators, LTX-2.3 and daVinci-MagiHuman, appear only in test and DFD.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 20261217
SYNTHFORENSICS = Path("data/synthforensics")
REAL_VIDEOS = {"ffpp": Path("data/original_sequences/youtube/c23/videos"),
               "dfd": Path("data/original_sequences/actors/c23/videos")}
DFD_LIST = Path("splits/part2_dfd_ids.txt")
CLIP_LIST = Path("splits/part2_clips.csv")

# Native frame rates, from the metadata of source videos 000-009 (the same within each generator).
GENERATOR_FPS = {"cogvideox": 8, "wan2-1": 16, "self-forcing": 16, "helios": 24,
                 "skyreels-v2": 24, "magi-1": 24, "ltx2-3": 24, "daVinci-MagiHuman": 25}
HELD_OUT = frozenset({"ltx2-3", "daVinci-MagiHuman"})
COMBOS_PER_SOURCE = {"train": 4, "val": 5, "dfd": 5}
N_DFD = 120
MAX_RATE_GAP = 0.10

CLIP_NAME = re.compile(r"(?P<source>.+?)_(?:cogvideox|daVinci-MagiHuman|helios|ltx_2-3|magi-1"
                       r"|self-forcing|skyreels-v2|wan2-1)_(?:t2v|i2v)\.mp4$")


def split_clips(split: str) -> dict[str, dict[tuple[str, str], str]]:
    """Source video -> {(mode, generator): CRF 23 clip path} for one SynthForensics split."""
    clips: dict[str, dict[tuple[str, str], str]] = {}
    for path in json.loads((SYNTHFORENSICS / f"{split}.json").read_text()):
        mode, _, version, generator, name = path.split("/")
        if version == "crf23":
            clips.setdefault(CLIP_NAME.match(name)["source"], {})[(mode, generator)] = path
    return clips


def rate_step(real_fps: float, generator_fps: float) -> int | None:
    """Keep every k-th real frame so the two rates differ by less than 10%; None if no k does."""
    k = max(1, round(real_fps / generator_fps))
    return k if abs(real_fps / k - generator_fps) < MAX_RATE_GAP * generator_fps else None


def assign(sources: list[str], fps: dict[str, float], combos: list[tuple[str, str]],
           per_source: int, rng: np.random.Generator) -> dict[str, list[tuple[str, str]]]:
    """Give each source video up to `per_source` frame-rate-matched combinations, keeping counts even."""
    counts = Counter(dict.fromkeys(combos, 0))
    chosen = {}
    for source in map(str, rng.permutation(sorted(sources))):
        options = [c for c in combos if rate_step(fps[source], GENERATOR_FPS[c[1]])]
        tiebreak = rng.permutation(len(options))
        ranked = sorted(range(len(options)), key=lambda i: (counts[options[i]], tiebreak[i]))
        chosen[source] = [options[i] for i in ranked[:per_source]]
        counts.update(chosen[source])
    return chosen


def draw_dfd() -> list[str]:
    sources = sorted(s for s in split_clips("test") if not s.isdigit())
    return sorted(map(str, np.random.default_rng(SEED).choice(sources, N_DFD, replace=False)))


def read_dfd_list() -> list[str]:
    return [line for line in DFD_LIST.read_text().splitlines() if line and not line.startswith("#")]


def video_fps(path: Path) -> float | None:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    return fps or None


def build_clip_list() -> list[dict]:
    test = split_clips("test")
    sets = {"train": split_clips("train"), "val": split_clips("val"),
            "test": {s: c for s, c in test.items() if s.isdigit()},
            "dfd": {s: test[s] for s in read_dfd_list()}}
    rng = np.random.default_rng(SEED)
    rows = []
    for name, clips in sets.items():
        real_dir = REAL_VIDEOS["dfd" if name == "dfd" else "ffpp"]
        fps = {s: video_fps(real_dir / f"{s}.mp4") for s in clips}
        missing = sorted(s for s, f in fps.items() if f is None)
        if missing:
            print(f"{name}: {len(missing)} real videos missing or unreadable, e.g. {missing[:3]}")
        sources = [s for s in clips if s not in missing]
        combos = sorted({c for per_source in clips.values() for c in per_source})
        if name == "test":
            picked = {s: combos for s in sources}
        else:
            if name != "dfd":
                combos = [c for c in combos if c[1] not in HELD_OUT]
            picked = assign(sources, fps, combos, COMBOS_PER_SOURCE[name], rng)
            unmatched = sorted(s for s, chosen in picked.items() if not chosen)
            if unmatched:
                print(f"{name}: no frame-rate match for {len(unmatched)} real videos: "
                      + ", ".join(f"{s} ({fps[s]:g} fps)" for s in unmatched))
        for source in sorted(picked):
            for mode, generator in picked[source]:
                rows.append({"split": name, "source": source, "mode": mode, "generator": generator,
                             "real_fps": round(fps[source], 3),
                             "real_step": rate_step(fps[source], GENERATOR_FPS[generator]) or "",
                             "clip": clips[source][(mode, generator)]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Part 2 clip lists.")
    parser.add_argument("step", choices=["dfd", "clips"])
    args = parser.parse_args()

    if args.step == "dfd":
        DFD_LIST.write_text(f"# {N_DFD} DFD source videos for Part 2, drawn from SynthForensics test.json\n"
                            f"# with numpy.random.default_rng({SEED}). Made by make_part2_splits.py.\n"
                            + "\n".join(draw_dfd()) + "\n")
        print(f"Wrote {DFD_LIST}")
        return

    rows = build_clip_list()
    with CLIP_LIST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for split in ("train", "val", "test", "dfd"):
        kept = [r for r in rows if r["split"] == split]
        matched = sum(1 for r in kept if r["real_step"])
        print(f"{split:5s} {len({r['source'] for r in kept}):4d} source videos, "
              f"{len(kept):5d} clips, {matched:5d} with a frame-rate-matched real video")
    print(f"Wrote {CLIP_LIST}")


if __name__ == "__main__":
    main()
