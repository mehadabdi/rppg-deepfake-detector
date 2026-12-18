"""Decoder rhythm (protocol Q5): how sharpness and motion repeat from frame to frame.

Most open video generators decode in groups of frames. A causal video VAE
decodes the first frame alone and then a fixed number of frames per latent step
(4 for most open models, 8 for LTX-2.3), and decoding quality depends on where a
frame sits in its group. Sharpness and frame-to-frame change then rise and fall
with a fixed period that camera footage doesn't have.

H.264 can make a similar beat. With x264's defaults a low-motion file is often
coded as P B B B P B B B, B-frames at a coarser quantizer, which also repeats
every four frames and can line up with the decoder's groups. So each frame's
picture type is recorded next to its measures, and every clip is also passed
through one fixed encode (`Reencoder`) to see whether the beat survives it.

Every frame is reduced to a gray image 320 px wide. `series` gives two numbers
per frame and `rhythm_score` how strongly they repeat with a given period.
"""

from __future__ import annotations

import contextlib
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .part2 import shuffle_order

WIDTH = 320
PERIODS = (4, 8)               # the primary measures: sharpness and change at both periods
EXPLORATORY_PERIODS = (24,)    # MAGI-1's one-second chunks
REENCODE = ("-c:v", "libx264", "-crf", "23", "-preset", "medium", "-pix_fmt", "yuv420p")

Versions = Dict[str, Tuple[int, bool]]   # clip name -> (step, average), as in rppg.clips.frames


def gray(frame: np.ndarray) -> np.ndarray:
    """A BGR frame as a float32 gray image WIDTH px wide (area interpolation)."""
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    height = max(1, round(image.shape[0] * WIDTH / image.shape[1]))
    return cv2.resize(image, (WIDTH, height), interpolation=cv2.INTER_AREA)


def series(images: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame sharpness (variance of the 3x3 Laplacian) and change (mean absolute
    difference from the previous frame) of a (frames, height, width) stack."""
    sharpness = np.array([cv2.Laplacian(image, cv2.CV_32F).var(dtype=np.float64) for image in images])
    change = np.abs(np.diff(images, axis=0)).mean(axis=(1, 2), dtype=np.float64)
    return sharpness, change


def rhythm_score(x: np.ndarray, period: int) -> float:
    """How strongly a series repeats every `period` frames.

    The series is cut into whole cycles from its first value and each position
    is averaged across the cycles. The score is the gap between the highest and
    lowest position average over their mean, so 0 means no beat at all. NaN with
    fewer than two cycles or a series that is zero throughout.
    """
    cycles = len(x) // period
    if cycles < 2:
        return float("nan")
    positions = np.asarray(x[:cycles * period], dtype=float).reshape(cycles, period).mean(axis=0)
    mean = positions.mean()
    return float(np.ptp(positions) / mean) if mean > 0 else float("nan")


def scores(sharpness: np.ndarray, change: np.ndarray,
           periods: Tuple[int, ...] = PERIODS + EXPLORATORY_PERIODS) -> Dict[str, float]:
    """Rhythm scores named as in the protocol: sharp4, change4, sharp8, ..."""
    return {f"{name}{period}": rhythm_score(x, period)
            for period in periods for name, x in (("sharp", sharpness), ("change", change))}


def codec_classes(types: str) -> List[str]:
    """Each frame's H.264 class: I, P, or B with its place in its run of B-frames.

    "B3.2" is the middle of a run of three. x264 codes the B-frames of a run at
    different quantizers (the middle one is a reference for the other two), so
    a B-frame's place matters as much as its type.
    """
    classes, i = [], 0
    while i < len(types):
        j = i
        while j < len(types) and types[j] == "B":
            j += 1
        if j == i:
            classes.append(types[i])
            i += 1
        else:
            classes += [f"B{j - i}.{k}" for k in range(1, j - i + 1)]
            i = j
    return classes


def adjusted_score(x: np.ndarray, labels: Sequence[Sequence[str]], period: int) -> float:
    """Rhythm left once frame types are accounted for.

    Over whole cycles, log x is regressed on dummy-coded frame classes (one
    sequence of labels per frame for each set in `labels`) and the residuals are
    folded at `period`. The score is the gap between the highest and lowest
    position average, in log units. NaN with fewer than two cycles, a value that
    isn't positive, or classes that fix each frame's position in the cycle, as a
    pattern repeating exactly every `period` frames does: such a clip can't tell
    the two apart.
    """
    cycles = len(x) // period
    x = np.asarray(x[:cycles * period], dtype=float)
    if cycles < 2 or not (x > 0).all():
        return float("nan")
    y = np.log(x)
    columns = [np.ones(len(y))]
    for frame_labels in labels:
        frame_labels = np.asarray(frame_labels[:len(y)])
        columns += [(frame_labels == value).astype(float) for value in np.unique(frame_labels)[1:]]
    design = np.column_stack(columns)
    position = np.arange(len(y)) % period
    with_position = np.column_stack([design] + [(position == k).astype(float) for k in range(1, period)])
    if np.linalg.matrix_rank(with_position) == np.linalg.matrix_rank(design):
        return float("nan")
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.ptp(residual.reshape(cycles, period).mean(axis=0)))


def frame_types(ffmpeg: str, path: str, n: int) -> str:
    """Picture type (I, P or B) of each of the first n frames, as ffmpeg's decoder reports them.

    Frames come out of ffmpeg in the same order and with the same timestamps as
    out of OpenCV, so the i-th letter belongs to the i-th frame OpenCV reads.
    """
    log = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(path), "-frames:v", str(n),
                          "-vf", "showinfo=checksum=0", "-f", "null", "-"],
                         capture_output=True, text=True, errors="replace").stderr
    # Frames already in the filter when the output stops are logged as well, so keep the first n by number.
    found = {int(i): t for i, t in re.findall(r"\bn:\s*(\d+)\b.*?\btype:([A-Z?])", log) if int(i) < n}
    if len(found) < n:
        tail = log.strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"ffmpeg reported {len(found)} of {n} frame types ({tail[0][:200]})")
    return "".join(found[i] for i in range(n))


class Reencoder:
    """Encodes frames with the protocol's command as they arrive, then reads the result back.

    Frames go to ffmpeg through a pipe, so a clip is never held in memory at
    full size. libx264 with yuv420p needs even sides, so an odd last row or
    column is dropped.
    """

    def __init__(self, ffmpeg: str, path: Path, fps: float):
        self.ffmpeg, self.path, self.fps = ffmpeg, Path(path), fps
        self.process: Optional[subprocess.Popen] = None
        self.count = 0

    def __enter__(self) -> "Reencoder":
        return self

    def __exit__(self, *_) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()

    def write(self, frame: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame[:frame.shape[0] // 2 * 2, :frame.shape[1] // 2 * 2])
        if self.process is None:
            height, width = frame.shape[:2]
            self.process = subprocess.Popen(
                [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-framerate", f"{self.fps:.6g}",
                 "-i", "pipe:0", *REENCODE, str(self.path)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.process.stdin.write(frame.data)
        except BrokenPipeError:
            raise RuntimeError(f"ffmpeg stopped early: {self._error()}") from None
        self.count += 1

    def finish(self) -> Tuple[np.ndarray, str]:
        """Wait for the encode, then return its gray frames and their picture types."""
        if self.process is None:
            raise RuntimeError("nothing to re-encode")
        _, err = self.process.communicate()
        if self.process.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {err.decode(errors='replace').strip()[-300:]}")
        images = read_gray(self.path)
        if len(images) != self.count:
            raise RuntimeError(f"re-encoded clip has {len(images)} frames instead of {self.count}")
        return images, frame_types(self.ffmpeg, str(self.path), self.count)

    def _error(self) -> str:
        message = self.process.stderr.read().decode(errors="replace").strip()
        self.process.wait()
        return message[-300:] or f"exit code {self.process.returncode}"


def read_gray(path: Path) -> np.ndarray:
    """Every frame of a video as a gray stack."""
    cap = cv2.VideoCapture(str(path))
    images = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            images.append(gray(frame))
    finally:
        cap.release()
    return np.stack(images) if images else np.empty((0, 0, WIDTH), np.float32)


def measure(path: str, versions: Versions, seconds: float = 4.0,
            ffmpeg: Optional[str] = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Q5 series for one video, read once and measured at several frame rates.

    `versions` maps each clip name to (step, average): every step-th frame of
    the first `seconds`, or the mean of each group of step frames. Clips that
    drop frames without averaging are also measured with their frames shuffled
    (seeded by the clip name) and, given `ffmpeg`, re-encoded. They also get the
    picture type of every frame they keep, of every frame read from the file
    when some were dropped, and of every frame of the re-encode.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    wanted = {name: int(seconds * fps / step + 1e-9) for name, (step, _) in versions.items()}
    plain = [name for name, (step, average) in versions.items() if not (average and step > 1)]
    needed = max(wanted[name] * step if average and step > 1 else (wanted[name] - 1) * step + 1
                 for name, (step, average) in versions.items())

    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        encoders = {}
        if ffmpeg:
            encoders = {name: stack.enter_context(Reencoder(ffmpeg, Path(tmp) / f"{i}.mp4", fps / versions[name][0]))
                        for i, name in enumerate(plain)}
        images, size = [], (0, 0)
        try:
            while len(images) < needed:
                ok, frame = cap.read()
                if not ok:
                    break
                index, size = len(images), (frame.shape[1], frame.shape[0])
                images.append(gray(frame))
                for name, encoder in encoders.items():
                    if index % versions[name][0] == 0 and encoder.count < wanted[name]:
                        encoder.write(frame)
        finally:
            cap.release()
        if not images:
            raise IOError(f"no frames in {path}")
        images = np.stack(images)
        types = frame_types(ffmpeg, path, len(images)) if ffmpeg else None

        out = {}
        for name, (step, average) in versions.items():
            if name in plain:
                clip = images[::step][:wanted[name]]
            else:
                # Gray conversion and area resizing are linear, so up to rounding this is
                # the same as averaging the full frames first, as rppg.clips does.
                n = min(wanted[name], len(images) // step)
                clip = images[:n * step].reshape(n, step, *images.shape[1:]).mean(axis=1)
            result = dict(zip(("sharpness", "change"), series(clip)))
            result.update(fps=fps / step, step=step, average=name not in plain, n_frames=len(clip),
                          frame_size=np.array(size))
            if name in plain:
                result.update(zip(("shuffled_sharpness", "shuffled_change"),
                                  series(clip[shuffle_order(name, len(clip))])))
                if types is not None:
                    result["types"] = np.array(types[::step][:len(clip)])
                    if step > 1:   # runs of B-frames are only visible at the file's own rate
                        result["source_types"] = np.array(types)
                if name in encoders:
                    reencoded, reencoded_types = encoders[name].finish()
                    result.update(zip(("reencoded_sharpness", "reencoded_change"), series(reencoded)))
                    result["reencoded_types"] = np.array(reencoded_types)
            out[name] = result
    return out
