import shutil
import subprocess

import numpy as np
import pytest

from rppg.rhythm import (Reencoder, WIDTH, adjusted_score, codec_classes, frame_types, gray, measure,
                         rhythm_score, scores, series)

try:
    from imageio_ffmpeg import get_ffmpeg_exe
    FFMPEG = get_ffmpeg_exe()
except (ImportError, RuntimeError):
    FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")


def test_rhythm_score_is_zero_without_a_beat():
    assert rhythm_score(np.full(40, 3.0), 4) == 0.0


def test_rhythm_score_measures_the_gap_between_positions():
    beat = np.tile([2.0, 1.0, 1.0, 1.0], 10)
    assert rhythm_score(beat, 4) == pytest.approx(1.0 / 1.25)
    assert rhythm_score(beat, 8) == pytest.approx(1.0 / 1.25)   # a 4-frame beat also repeats every 8
    assert rhythm_score(beat, 3) < 0.1


def test_rhythm_score_uses_whole_cycles_from_the_first_value():
    x = np.r_[np.tile([2.0, 1.0, 1.0, 1.0], 3), 100.0, 100.0]   # the leftover tail is ignored
    assert rhythm_score(x, 4) == pytest.approx(1.0 / 1.25)


def test_rhythm_score_needs_two_cycles_and_a_positive_mean():
    assert np.isnan(rhythm_score(np.ones(7), 4))
    assert np.isnan(rhythm_score(np.zeros(16), 4))


def test_scores_are_named_like_the_protocol():
    assert list(scores(np.ones(96), np.ones(95))) == ["sharp4", "change4", "sharp8", "change8", "sharp24", "change24"]


def test_codec_classes_name_each_b_frame_by_its_place_in_the_run():
    assert codec_classes("IBBBPBBPBPP") == ["I", "B3.1", "B3.2", "B3.3", "P", "B2.1", "B2.2", "P", "B1.1", "P", "P"]


def test_adjusted_score_removes_a_beat_that_frame_types_explain():
    types = "I" + "BBBP" * 5 + "BP" + "BBBP" * 5 + "BP" + "BBBP" * 4   # the pattern shifts twice
    classes = codec_classes(types)
    codec = np.array([1.2 if c in "IP" else 1.0 for c in classes])
    beat = np.where(np.arange(len(classes)) % 4 == 1, 1.08, 1.0)
    assert adjusted_score(codec, [classes], 4) == pytest.approx(0.0, abs=1e-9)
    assert adjusted_score(codec * beat, [classes], 4) == pytest.approx(np.log(1.08), rel=0.15)


def test_adjusted_score_is_undefined_when_frame_types_fix_the_position():
    classes = codec_classes("I" + "BBBP" * 10)   # every cycle the same: position and type can't be told apart
    assert np.isnan(adjusted_score(np.ones(41), [classes], 4))


def test_adjusted_score_needs_two_cycles_and_positive_values():
    assert np.isnan(adjusted_score(np.ones(7), [list("PBPBPBP")], 4))
    assert np.isnan(adjusted_score(np.r_[np.ones(7), 0.0], [list("PBBPBPBB")], 4))


def test_gray_is_320_wide_and_keeps_the_aspect_ratio():
    image = gray(np.zeros((1080, 1920, 3), np.uint8))
    assert image.shape == (180, WIDTH) and image.dtype == np.float32


def test_series_matches_a_hand_computed_laplacian_and_difference():
    a = np.zeros((5, 5), np.float32)
    a[2, 2] = 4.0
    b = a + 1.0
    sharpness, change = series(np.stack([a, b]))
    lap = np.zeros((5, 5))
    lap[2, 2], lap[1, 2], lap[3, 2], lap[2, 1], lap[2, 3] = -16, 4, 4, 4, 4   # kernel [[0,1,0],[1,-4,1],[0,1,0]]
    assert sharpness == pytest.approx([lap.var(), lap.var()])
    assert change == pytest.approx([1.0])


def _video(path, n, fps=30.0, size=(64, 48)):
    """A lossless test clip: frame i has gray level i and a bright square that moves 1 px a frame."""
    process = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                                "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-framerate", str(fps),
                                "-i", "pipe:0", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)],
                               stdin=subprocess.PIPE)
    for i in range(n):
        frame = np.full((size[1], size[0], 3), i, np.uint8)
        frame[10:20, i % 40:i % 40 + 10] = 255
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    assert process.wait() == 0


@needs_ffmpeg
def test_measure_reads_each_rate_like_rppg_clips(tmp_path):
    path = tmp_path / "clip.mp4"
    _video(path, 130)
    out = measure(str(path), {"v__step4": (4, False), "v__step4_avg": (4, True), "v__step1": (1, False)},
                  seconds=4.0, ffmpeg=FFMPEG)
    plain, averaged, full = out["v__step4"], out["v__step4_avg"], out["v__step1"]
    assert plain["n_frames"] == averaged["n_frames"] == 30 and full["n_frames"] == 120
    assert plain["fps"] == pytest.approx(7.5) and tuple(plain["frame_size"]) == (64, 48)
    assert len(plain["sharpness"]) == 30 and len(plain["change"]) == 29
    assert len(str(plain["types"])) == 30 and len(str(full["types"])) == 120
    assert str(plain["source_types"]) == str(full["types"]) and "source_types" not in full
    assert len(plain["reencoded_sharpness"]) == 30 and len(str(plain["reencoded_types"])) == 30
    assert "reencoded_sharpness" not in averaged and "types" not in averaged
    # Keeping every 4th frame of a steadily changing clip gives about 4 times the change; shuffling gives more.
    assert np.median(plain["change"]) > np.median(full["change"]) * 3
    assert np.median(plain["shuffled_change"]) > np.median(plain["change"])


@needs_ffmpeg
def test_reencoder_round_trip_keeps_frames_and_reports_types(tmp_path):
    levels = 20 * np.arange(12)
    with Reencoder(FFMPEG, tmp_path / "out.mp4", 25.0) as encoder:
        for level in levels:
            encoder.write(np.full((48, 63, 3), level, np.uint8))   # the odd width is trimmed to 62
        images, types = encoder.finish()
    assert images.shape == (12, round(48 * WIDTH / 62), WIDTH)
    assert len(types) == 12 and types[0] == "I"
    assert images.mean(axis=(1, 2)) == pytest.approx(levels, abs=6)   # lossy, but in order


@needs_ffmpeg
def test_frame_types_reports_every_frame(tmp_path):
    path = tmp_path / "clip.mp4"
    _video(path, 20)
    types = frame_types(FFMPEG, str(path), 20)
    assert len(types) == 20 and set(types) <= set("IPB")
