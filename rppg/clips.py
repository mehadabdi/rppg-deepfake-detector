"""Color traces for Part 2: face regions, background patches and the whole frame.

`extract_clip` reads the first few seconds of a video, optionally at a lower
frame rate, and returns the mean RGB of every region in every frame. All Part 2
measures are computed from these traces afterwards, so each video is decoded
only once per frame rate.

Lower frame rates come from keeping every k-th frame (`step`), which leaves each
frame's noise as it was, or from averaging each group of k frames (`average`),
which acts like a camera whose shutter stays open for the whole frame.
"""

from __future__ import annotations

from typing import Dict, Iterator, Tuple

import cv2
import numpy as np

from .landmarks import LANDMARK_REGIONS, POOLED, LandmarkTracker, region_rects
from .video import _rect_means

FACE_POOLS = {**POOLED, "face": LANDMARK_REGIONS}
BACKGROUND = ("background_left", "background_right")
PATCH, INSET = 0.10, 0.05   # background square side and corner inset, as fractions of frame height
FACE_MARGIN = 0.20          # the face box is enlarged by this much before checking for overlap

Rect = Tuple[int, int, int, int]


def background_rects(width: int, height: int) -> Dict[str, Rect]:
    """Square patches in the top-left and top-right corners."""
    side, inset = round(PATCH * height), round(INSET * height)
    return {"background_left": (inset, inset, inset + side, inset + side),
            "background_right": (width - inset - side, inset, width - inset, inset + side)}


def overlaps(box: np.ndarray, rect: Rect, margin: float = FACE_MARGIN) -> bool:
    """Whether an (x, y, w, h) face box, enlarged by `margin`, touches an (x0, y0, x1, y1) rectangle."""
    x, y, w, h = box
    x0, y0 = x - margin * w / 2, y - margin * h / 2
    x1, y1 = x + w * (1 + margin / 2), y + h * (1 + margin / 2)
    return x0 < rect[2] and rect[0] < x1 and y0 < rect[3] and rect[1] < y1


def frames(cap, fps: float, seconds: float, step: int = 1, average: bool = False) -> Iterator[np.ndarray]:
    """The first `seconds` of a capture at fps / step: every step-th frame, or the mean of each group."""
    wanted = int(seconds * fps / step + 1e-9)
    group, index, produced = [], 0, 0
    while produced < wanted:
        ok, frame = cap.read()
        if not ok:
            return
        if average and step > 1:
            group.append(frame.astype(np.float32))
            if len(group) == step:
                yield np.mean(group, axis=0)
                group, produced = [], produced + 1
        elif index % step == 0:
            yield frame
            produced += 1
        index += 1


def extract_clip(path: str, seconds: float = 4.0, step: int = 1, average: bool = False) -> Dict[str, np.ndarray]:
    """Per-frame mean RGB of the landmark regions, pooled face regions, background patches and whole frame.

    Frames before the face is first found are skipped (counted in `n_skipped`).
    `counts` holds each landmark region's pixel count, `bg_overlap` whether each
    background patch touched the enlarged face box, and `found` whether the
    detector saw the face in that frame (otherwise the last position is held).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"could not open {path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    tracker = LandmarkTracker()
    names = list(LANDMARK_REGIONS)
    rows: Dict[str, list] = {name: [] for name in [*names, *FACE_POOLS, *BACKGROUND, "frame"]}
    counts, boxes, overlap, found = [], [], [], []
    n_frames = skipped = 0
    size = (0, 0)
    try:
        for frame in frames(cap, native_fps, seconds, step, average):
            n_frames += 1
            image = frame if frame.dtype == np.uint8 else np.clip(np.rint(frame), 0, 255).astype(np.uint8)
            state = tracker.update(image)
            if state is None:
                skipped += 1
                continue
            size = (frame.shape[1], frame.shape[0])
            rects = {**region_rects(LandmarkTracker.points(state), frame.shape), **background_rects(*size),
                     "frame": (0, 0, *size)}
            means = _rect_means(frame, rects)
            for name in [*names, *BACKGROUND, "frame"]:
                rows[name].append(means[name][0])
            pixels = np.array([means[name][1] for name in names], dtype=float)
            values = np.array([means[name][0] for name in names])
            for pool, members in FACE_POOLS.items():
                idx = [names.index(m) for m in members]
                weights, seen = pixels[idx], pixels[idx] > 0
                rows[pool].append((values[idx][seen] * weights[seen, None]).sum(axis=0) / weights[seen].sum()
                                  if seen.any() else np.full(3, np.nan))
            box = LandmarkTracker.box(state)
            counts.append(pixels)
            boxes.append(box)
            overlap.append([overlaps(box, rects[name]) for name in BACKGROUND])
            found.append(tracker.detected)
    finally:
        cap.release()
    if not boxes:
        raise RuntimeError("no face found")
    return {"fps": native_fps / step, "native_fps": native_fps, "step": step, "average": average,
            "n_frames": n_frames, "n_skipped": skipped, "frame_size": np.array(size),
            "counts": np.array(counts), "boxes": np.array(boxes), "bg_overlap": np.array(overlap),
            "found": np.array(found), **{name: np.array(v, dtype=float) for name, v in rows.items()}}
