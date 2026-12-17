"""Face tracking and skin-region color extraction from video."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Union

import cv2
import numpy as np

# Skin regions as fractions of the face box: (x0, y0, x1, y1).
# Chosen to avoid eyes, eyebrows, nostrils and mouth, which move and aren't skin.
REGIONS: Dict[str, tuple] = {
    "forehead":    (0.30, 0.08, 0.70, 0.25),
    "left_cheek":  (0.15, 0.50, 0.38, 0.72),
    "right_cheek": (0.62, 0.50, 0.85, 0.72),
}

_CASCADE = "haarcascade_frontalface_default.xml"
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def load_face_detector() -> cv2.CascadeClassifier:
    """Haar face detector. OpenCV 5 wheels no longer ship the cascade files,
    so a copy lives in models/; fall back to cv2.data on OpenCV 4."""
    paths = [os.path.join(_MODELS_DIR, _CASCADE)]
    if hasattr(cv2, "data"):
        paths.append(os.path.join(cv2.data.haarcascades, _CASCADE))
    for path in paths:
        if os.path.isfile(path):
            detector = cv2.CascadeClassifier(path)
            if not detector.empty():
                return detector
    raise FileNotFoundError(f"could not load {_CASCADE}; expected it in {_MODELS_DIR}")


class FaceTracker:
    """Detect the largest face per frame and stabilize the box.

    Raw detections jitter by a few pixels every frame. Since each region's color
    is a spatial average, that jitter shifts which pixels are averaged and adds
    noise in exactly the band where the pulse lives. The tracker therefore barely
    moves the box for small changes (jitter) and follows quickly for large ones
    (real head movement).
    """

    def __init__(self, move_thresh: float = 0.06, size_thresh: float = 0.08,
                 slow: float = 0.03, fast: float = 0.5, min_size: int = 80,
                 detect_width: int = 480, detect_every: int = 1):
        self.detector = load_face_detector()
        self.move_thresh, self.size_thresh = move_thresh, size_thresh
        self.slow, self.fast, self.min_size = slow, fast, min_size
        self.detect_width, self.detect_every = detect_width, max(1, detect_every)
        self.box: Optional[np.ndarray] = None
        self.detected = False  # whether the last update found a face
        self._frame = 0

    def _detect(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Largest face as (x, y, w, h) in full-resolution pixels. Detection runs on a
        downscaled copy for speed; the box is only used to place the regions."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = min(1.0, self.detect_width / gray.shape[1])
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        min_px = max(24, int(self.min_size * scale))
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                               minSize=(min_px, min_px))
        if len(faces) == 0:
            return None
        return np.array(max(faces, key=lambda f: f[2] * f[3]), dtype=float) / scale

    def update(self, frame: np.ndarray) -> Optional[np.ndarray]:
        self._frame += 1
        if self.box is not None and (self._frame - 1) % self.detect_every:
            self.detected = True  # between detections the box holds still
            return self.box
        det = self._detect(frame)
        self.detected = det is not None
        if not self.detected:
            return self.box  # keep the last box through brief misses
        if self.box is None:
            self.box = det
            return self.box
        w = self.box[2]
        center_shift = np.abs((det[:2] + det[2:] / 2) - (self.box[:2] + self.box[2:] / 2)).max() / w
        size_change = abs(det[2] - w) / w
        rate = self.fast if (center_shift > self.move_thresh or size_change > self.size_thresh) else self.slow
        self.box = (1 - rate) * self.box + rate * det
        return self.box


@dataclass
class Traces:
    fps: float
    rgb: Dict[str, np.ndarray]           # region -> (N, 3) mean R, G, B per frame
    boxes: Optional[np.ndarray]          # (N, 4) face boxes, None if a fixed box was used
    n_frames: int
    n_missed: int

    @property
    def luminance(self) -> np.ndarray:
        return self.rgb["combined"].mean(axis=1)


def _rect_means(frame: np.ndarray, rects: Dict[str, tuple]) -> Dict[str, tuple]:
    """Mean R, G, B and pixel count inside each (x0, y0, x1, y1) rectangle."""
    out = {}
    for name, (x0, y0, x1, y1) in rects.items():
        patch = frame[y0:y1, x0:x1]
        if patch.size == 0:
            out[name] = (np.full(3, np.nan), 0)
        else:
            out[name] = (patch.reshape(-1, 3).mean(axis=0)[::-1], patch.shape[0] * patch.shape[1])
    return out


def extract_traces(source: Union[str, int], fixed_box: Optional[Sequence[int]] = None,
                   show: bool = False, max_seconds: Optional[float] = None,
                   detect_every: int = 1, regions: str = "box") -> Traces:
    """Read a video file (or webcam index) and return per-region color traces.

    regions="box" places forehead and cheek regions inside a Haar face box.
    regions="landmarks" places seven regions from YuNet landmarks (forehead,
    cheeks, upper lip, both sides of the mouth, chin) and adds pooled
    "upper_face" and "lower_face" traces, pixel-weighted, for a stronger signal.

    For a webcam, frames are processed as they arrive (no compression step) and
    the frame rate is measured from timestamps, since cameras rarely deliver
    exactly the rate they report.
    """
    from .landmarks import LANDMARK_REGIONS, POOLED, LandmarkTracker, region_rects

    if regions not in ("box", "landmarks"):
        raise ValueError("regions must be 'box' or 'landmarks'")
    use_landmarks = regions == "landmarks" and fixed_box is None
    names = list(LANDMARK_REGIONS) if use_landmarks else list(REGIONS)
    live = isinstance(source, int)
    if live and max_seconds is None:
        max_seconds = 60.0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"could not open {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fixed_box is not None:
        tracker = None
    elif use_landmarks:
        tracker = LandmarkTracker(detect_every=detect_every)
    else:
        tracker = FaceTracker(detect_every=detect_every)

    rows: Dict[str, list] = {name: [] for name in names}
    pooled_rows: Dict[str, list] = {name: [] for name in POOLED} if use_landmarks else {}
    boxes, stamps = [], []
    n_frames = n_missed = 0
    start = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic() - start
            if max_seconds is not None and (now if live else (n_frames + 1) / fps) > max_seconds:
                break
            n_frames += 1

            if tracker is not None:
                state = tracker.update(frame)
                n_missed += not tracker.detected
                if state is None:
                    continue  # no face seen yet
                box = LandmarkTracker.box(state) if use_landmarks else state
                boxes.append(np.array(box, dtype=float))
            else:
                box = fixed_box

            if use_landmarks:
                rects = region_rects(LandmarkTracker.points(state), frame.shape)
            else:
                x, y, w, h = (int(v) for v in box)
                rects = {n: (x + int(f[0] * w), y + int(f[1] * h), x + int(f[2] * w), y + int(f[3] * h))
                         for n, f in REGIONS.items()}
            means = _rect_means(frame, rects)
            for name in names:
                rows[name].append(means[name][0])
            for pooled, out in pooled_rows.items():
                weights = np.array([means[m][1] for m in POOLED[pooled]], dtype=float)
                values = np.array([means[m][0] for m in POOLED[pooled]])
                seen = weights > 0
                out.append((values[seen] * weights[seen, None]).sum(axis=0) / weights[seen].sum()
                           if seen.any() else np.full(3, np.nan))
            stamps.append(now)

            if show:
                elapsed = now if live else n_frames / fps
                for x0, y0, x1, y1 in rects.values():
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(frame, f"{elapsed:5.1f} s" + (f" / {max_seconds:.0f} s" if live else ""),
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("rPPG regions (q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()

    if not rows["forehead"]:
        raise RuntimeError("no face found; try better lighting or pass a fixed box")
    if live and len(stamps) > 1 and stamps[-1] > stamps[0]:
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    rgb = {name: np.array(values, dtype=float) for name, values in rows.items()}
    rgb.update({name: np.array(values, dtype=float) for name, values in pooled_rows.items()})
    rgb["combined"] = np.nanmean(np.stack([rgb[name] for name in names]), axis=0)
    return Traces(fps=fps, rgb=rgb, boxes=np.array(boxes) if boxes else None,
                  n_frames=n_frames, n_missed=n_missed)
