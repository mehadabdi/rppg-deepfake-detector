import cv2
import numpy as np

from rppg.clip_reference import face_crop, face_crops, frame_indices


def test_frame_indices_spread_over_the_whole_clip():
    assert frame_indices(100).tolist() == [0, 14, 28, 42, 57, 71, 85, 99]
    assert frame_indices(5).tolist() == [0, 1, 2, 3, 4]


def test_face_crop_is_a_square_around_the_box_with_a_margin():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert face_crop(frame, (300, 200, 100, 80), margin=0.2).shape == (120, 120, 3)


def test_face_crop_stays_inside_the_frame():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert face_crop(frame, (-30, -30, 100, 100), margin=0.0).shape == (70, 70, 3)
    assert face_crop(frame, (700, 500, 50, 50)).size == 0


def test_face_crops_choose_frames_within_each_clip(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
    for i in range(130):
        writer.write(np.full((48, 64, 3), i, np.uint8))
    writer.release()
    out = face_crops(path, {"a__step1": 1, "a__step4": 4})
    assert out["a__step1"]["frames"].tolist() == [0, 17, 34, 51, 68, 85, 102, 119]
    assert out["a__step4"]["frames"].tolist() == [0, 16, 32, 48, 68, 84, 100, 116]
    assert not out["a__step1"]["found"].any() and out["a__step1"]["crops"] == []   # no face to find
