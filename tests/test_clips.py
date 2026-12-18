import numpy as np

from rppg.clips import background_rects, frames, overlaps


class FakeCapture:
    """Stands in for cv2.VideoCapture: frame i is filled with the value i."""

    def __init__(self, n, shape=(4, 6, 3)):
        self._frames = [np.full(shape, i, dtype=np.uint8) for i in range(n)]

    def read(self):
        return (True, self._frames.pop(0)) if self._frames else (False, None)


def test_frames_keeps_every_kth_frame_for_the_requested_seconds():
    out = list(frames(FakeCapture(200), fps=30, seconds=4, step=4))
    assert len(out) == 30
    assert [int(f[0, 0, 0]) for f in out[:3]] == [0, 4, 8]


def test_frames_can_average_each_group_instead():
    out = list(frames(FakeCapture(200), fps=30, seconds=4, step=4, average=True))
    assert len(out) == 30
    assert out[0][0, 0, 0] == 1.5 and out[1][0, 0, 0] == 5.5


def test_frames_stops_when_the_video_ends():
    assert len(list(frames(FakeCapture(10), fps=25, seconds=4))) == 10


def test_background_patches_sit_in_the_top_corners():
    rects = background_rects(1920, 1080)
    assert rects["background_left"] == (54, 54, 162, 162)
    assert rects["background_right"] == (1758, 54, 1866, 162)


def test_overlap_check_uses_the_enlarged_face_box():
    patch = (0, 0, 100, 100)
    assert not overlaps(np.array([120, 120, 100, 100]), patch, margin=0.0)
    assert overlaps(np.array([105, 105, 100, 100]), patch, margin=0.2)
