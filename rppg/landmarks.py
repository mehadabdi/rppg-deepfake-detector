"""Landmark-based skin regions (YuNet: eyes, nose tip, mouth corners).

The Haar box only says roughly where the face is. Five landmarks let every region
sit at the same place on every face, including small regions right around the
mouth, which is the area mouth-only manipulations such as NeuralTextures edit.
All sizes scale with the distance between the eyes, so regions follow the face
as it moves closer or further away.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

_MODEL = "face_detection_yunet_2023mar.onnx"
_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

UPPER = ["forehead", "left_cheek", "right_cheek"]           # outside the mouth area
LOWER = ["upper_lip", "left_mouth", "right_mouth", "chin"]   # around the mouth
LANDMARK_REGIONS = UPPER + LOWER
POOLED = {"upper_face": UPPER, "lower_face": LOWER}

Rect = Tuple[int, int, int, int]


def load_landmark_detector() -> cv2.FaceDetectorYN:
    path = os.path.join(_MODELS_DIR, _MODEL)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing {path}")
    return cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 50)


def region_rects(points: np.ndarray, frame_shape) -> Dict[str, Rect]:
    """Rectangles (x0, y0, x1, y1) for each region from five landmarks.

    points: (5, 2) array of eye, eye, nose tip, mouth corner, mouth corner in any
    left/right order (they are sorted here, in image coordinates).
    """
    eyes = points[:2][np.argsort(points[:2, 0])]
    mouth = points[3:5][np.argsort(points[3:5, 0])]
    nose = points[2]
    eye_mid, mouth_mid = eyes.mean(axis=0), mouth.mean(axis=0)
    d = float(np.linalg.norm(eyes[1] - eyes[0])) + 1e-6
    down = (mouth_mid - eye_mid) / (np.linalg.norm(mouth_mid - eye_mid) + 1e-6)
    right = (eyes[1] - eyes[0]) / d

    def rect(center, w, h):
        cx, cy = center
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    lip_gap = max(np.dot(mouth_mid - nose, down), 0.15 * d)
    rects = {
        "forehead": rect(eye_mid - 0.62 * d * down, 1.2 * d, 0.42 * d),
        "left_cheek": rect(eyes[0] + 0.50 * d * down - 0.06 * d * right, 0.45 * d, 0.34 * d),
        "right_cheek": rect(eyes[1] + 0.50 * d * down + 0.06 * d * right, 0.45 * d, 0.34 * d),
        "upper_lip": rect(nose + 0.62 * lip_gap * down, 0.6 * d, 0.32 * lip_gap),
        "left_mouth": rect(mouth[0] - 0.30 * d * right + 0.05 * d * down, 0.32 * d, 0.5 * d),
        "right_mouth": rect(mouth[1] + 0.30 * d * right + 0.05 * d * down, 0.32 * d, 0.5 * d),
        "chin": rect(mouth_mid + 0.48 * d * down, 0.7 * d, 0.28 * d),
    }
    h, w = frame_shape[:2]
    out = {}
    for name, (x0, y0, x1, y1) in rects.items():
        out[name] = (int(np.clip(x0, 0, w - 1)), int(np.clip(y0, 0, h - 1)),
                     int(np.clip(x1, 1, w)), int(np.clip(y1, 1, h)))
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


class LandmarkTracker:
    """YuNet face + landmarks with the same jitter suppression as FaceTracker:
    small changes barely move the estimate, large ones (real movement) are followed."""

    def __init__(self, move_thresh: float = 0.08, slow: float = 0.1, fast: float = 0.6,
                 detect_width: int = 480, detect_every: int = 1):
        self.detector = load_landmark_detector()
        self.move_thresh, self.slow, self.fast = move_thresh, slow, fast
        self.detect_width, self.detect_every = detect_width, max(1, detect_every)
        self.state: Optional[np.ndarray] = None   # 14 values: box (4) + 5 landmarks (10)
        self.detected = False
        self._frame = 0
        self._size = None

    def _detect(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """All faces as rows of box (4) + landmarks (10) + score, in full-resolution pixels."""
        scale = min(1.0, self.detect_width / frame.shape[1])
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        size = (small.shape[1], small.shape[0])
        if size != self._size:
            self.detector.setInputSize(size)
            self._size = size
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return None
        faces = faces[:, :15].astype(float)
        faces[:, :14] /= scale
        return faces

    def _pick(self, faces: np.ndarray) -> np.ndarray:
        """Stay on the face being tracked; otherwise take the most confident one.
        (Picking the largest box can lock onto a face-like object in the background.)"""
        if self.state is not None:
            ious = np.array([_iou(self.state[:4], f[:4]) for f in faces])
            if ious.max() > 0.2:
                return faces[int(np.argmax(ious))][:14]
        return faces[int(np.argmax(faces[:, 14]))][:14]

    def update(self, frame: np.ndarray) -> Optional[np.ndarray]:
        self._frame += 1
        if self.state is not None and (self._frame - 1) % self.detect_every:
            self.detected = True
            return self.state
        faces = self._detect(frame)
        self.detected = faces is not None
        if faces is None:
            return self.state
        det = self._pick(faces)
        if self.state is None:
            self.state = det
            return self.state
        pts_old, pts_new = self.state[4:].reshape(5, 2), det[4:].reshape(5, 2)
        d = np.linalg.norm(pts_old[1] - pts_old[0]) + 1e-6
        moved = np.linalg.norm(pts_new - pts_old, axis=1).mean() / d
        rate = self.fast if moved > self.move_thresh else self.slow
        self.state = (1 - rate) * self.state + rate * det
        return self.state

    @staticmethod
    def points(state: np.ndarray) -> np.ndarray:
        return state[4:14].reshape(5, 2)

    @staticmethod
    def box(state: np.ndarray) -> np.ndarray:
        return state[:4]
