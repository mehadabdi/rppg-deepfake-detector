"""CLIP reference for Part 2 (protocol, Q4): what a generic image model sees in the face.

Harraq & Aldwairi (2026) found that frozen CLIP features detect generated faces
about as well as rPPG features do, so a pulse or rhythm detector has to beat
this baseline to show it adds anything. For every clip the face is cropped in
8 evenly spaced frames of the first 4 s, each crop is embedded by OpenAI's CLIP
ViT-B/32 with its weights frozen, and the 8 unit-length embeddings are averaged.

Reading frames and cropping faces needs only OpenCV, so it can run in worker
processes. The model itself (torch and open_clip) is loaded only by `Embedder`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .clips import FACE_MARGIN
from .landmarks import load_landmark_detector

FRAMES = 8
MODEL, WEIGHTS = "ViT-B-32-quickgelu", "openai"   # OpenAI's weights were trained with QuickGELU
DETECT_WIDTH = 480                                  # the face tracker's detection width

Box = Tuple[float, float, float, float]


def frame_indices(n: int, k: int = FRAMES) -> np.ndarray:
    """k evenly spaced frame indices over n frames, first and last included."""
    return np.unique(np.linspace(0, n - 1, min(k, n)).round().astype(int))


@lru_cache(maxsize=1)
def _detector() -> cv2.FaceDetectorYN:
    return load_landmark_detector()   # loaded once per process


def face_box(detector: cv2.FaceDetectorYN, frame: np.ndarray) -> Optional[Box]:
    """(x, y, w, h) of the most confident face in a frame, or None."""
    scale = min(1.0, DETECT_WIDTH / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None or len(faces) == 0:
        return None
    best = faces[int(np.argmax(faces[:, 14]))]
    return tuple(float(v) / scale for v in best[:4])


def face_crop(frame: np.ndarray, box: Box, margin: float = FACE_MARGIN) -> np.ndarray:
    """A square RGB crop around the face box, enlarged by `margin` and kept inside the frame."""
    x, y, w, h = box
    side = (1 + margin) * max(w, h)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(max(0, round(cx - side / 2))), int(max(0, round(cy - side / 2)))
    x1, y1 = int(min(frame.shape[1], round(cx + side / 2))), int(min(frame.shape[0], round(cy + side / 2)))
    crop = frame[y0:y1, x0:x1]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if crop.size else crop


def face_crops(path: str, versions: Dict[str, int], seconds: float = 4.0) -> Dict[str, dict]:
    """Face crops in FRAMES evenly spaced frames of each clip read from one video.

    `versions` maps clip names to their step (every step-th frame, as in
    rppg.clips.frames). Frames are chosen within each clip, read once, and a
    frame without a face is left out of that clip's crops.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    chosen = {name: frame_indices(int(seconds * fps / step + 1e-9)) * step for name, step in versions.items()}
    wanted = set(np.concatenate(list(chosen.values())).tolist())
    detector = _detector()
    crops: Dict[int, Optional[np.ndarray]] = {}
    try:
        for index in range(max(wanted) + 1):
            if index not in wanted:
                if not cap.grab():
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                break
            box = face_box(detector, frame)
            crop = face_crop(frame, box) if box is not None else None
            crops[index] = crop if crop is not None and crop.size else None   # off the frame counts as no face
    finally:
        cap.release()
    return {name: {"frames": indices,
                   "found": np.array([crops.get(int(i)) is not None for i in indices]),
                   "crops": [crops[int(i)] for i in indices if crops.get(int(i)) is not None]}
            for name, indices in chosen.items()}


class Embedder:
    """OpenAI's CLIP ViT-B/32, frozen, on the CPU."""

    def __init__(self, threads: Optional[int] = None):
        import open_clip
        import torch

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=WEIGHTS)
        self.model.eval()

    def __call__(self, crops: List[np.ndarray]) -> np.ndarray:
        """Unit-length image embeddings, one row per RGB crop."""
        from PIL import Image

        batch = self.torch.stack([self.preprocess(Image.fromarray(crop)) for crop in crops])
        with self.torch.no_grad():
            features = self.model.encode_image(batch).float()
        return (features / features.norm(dim=-1, keepdim=True)).numpy()
